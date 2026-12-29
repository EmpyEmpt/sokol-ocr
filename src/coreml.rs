//! Synchronous Core ML inference. Call from a worker thread, especially on first load.

use sha2::{Digest, Sha256};
use std::ffi::{CStr, CString, OsStr, c_void};
use std::fs::{self, File};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

pub const HEIGHT: usize = 32;
pub const STRIDE: usize = 4;
pub const CLASSES: usize = crate::ALPHABET.len();
const ALPHABET_JSON: &[u8] = include_bytes!("../training/alphabet.json");

/// Allowed devices for Core ML. The framework chooses the device for each operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Compute {
    // These discriminants match Apple's public MLComputeUnits constants.
    Cpu = 0,
    CpuGpu = 1,
    All = 2,
    CpuNeuralEngine = 3,
}

unsafe extern "C" {
    fn geteuid() -> u32;
    fn sokol_coreml_environment(
        root: *mut u8,
        root_size: usize,
        build: *mut u8,
        build_size: usize,
        error: *mut u8,
        error_size: usize,
    ) -> bool;
    fn sokol_coreml_compile(
        source: *const u8,
        destination: *const u8,
        error: *mut u8,
        error_size: usize,
    ) -> bool;
    fn sokol_coreml_open(
        path: *const u8,
        compute: i32,
        alphabet: *const u8,
        alphabet_size: usize,
        height: usize,
        classes: usize,
        error: *mut u8,
        error_size: usize,
    ) -> *mut c_void;
    fn sokol_coreml_close(handle: *mut c_void);
    fn sokol_coreml_half(handle: *mut c_void) -> bool;
    fn sokol_coreml_lanes(handle: *mut c_void) -> usize;
    fn sokol_coreml_row_widths(handle: *mut c_void) -> u64;
    fn sokol_coreml_widen(src: *const u16, count: usize, target: *mut f32);
    fn sokol_coreml_peaks(src: *const u16, count: usize, classes: usize, peaks: *mut f32) -> bool;
    fn sokol_coreml_token(src: *const u16, classes: usize, top: f32, confidence: *mut f32)
    -> usize;
    fn sokol_coreml_predict_typed(
        handle: *mut c_void,
        image: *const f32,
        length: usize,
        batch: usize,
        height: usize,
        width: usize,
        logits: *mut c_void,
        half: bool,
        tokens: bool,
        steps: usize,
        classes: usize,
        error: *mut u8,
        error_size: usize,
    ) -> bool;
}

fn text(buffer: &[u8]) -> String {
    CStr::from_bytes_until_nul(buffer)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn c_path(path: &Path) -> Result<CString, String> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| "NUL in model path".to_owned())
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Token {
    pub index: u32,
    pub confidence: f32,
}

/// A single model instance. The input height and output alphabet size
/// are fixed at load time, while the temporal dimension is model-specific.
pub(crate) struct Model<const H: usize = HEIGHT, const C: usize = CLASSES>(NonNull<c_void>);

// SAFETY: MLModel has no thread affinity. All use of each instance is serialized
// by its owner's mutex. The handle is Send but not Sync.
unsafe impl<const H: usize, const C: usize> Send for Model<H, C> {}

impl<const H: usize, const C: usize> Drop for Model<H, C> {
    fn drop(&mut self) {
        // SAFETY: open returned a retained object owned only by this handle.
        unsafe { sokol_coreml_close(self.0.as_ptr()) }
    }
}

impl<const H: usize, const C: usize> Model<H, C> {
    pub(crate) fn open(
        path: &CStr,
        compute: Compute,
        alphabet_json: &[u8],
    ) -> Result<Self, String> {
        let mut error = [0; 1024];
        // SAFETY: all input and error buffers live through the synchronous call.
        let ptr = unsafe {
            sokol_coreml_open(
                path.as_ptr().cast(),
                compute as i32,
                alphabet_json.as_ptr(),
                alphabet_json.len(),
                H,
                C,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        NonNull::new(ptr).map(Self).ok_or_else(|| {
            format!(
                "Core ML could not load {} ({compute:?}): {}",
                path.to_string_lossy(),
                text(&error)
            )
        })
    }

    pub(crate) fn predict(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        steps: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        if self.half() && self.lanes() == 0 {
            let mut half = Vec::new();
            self.predict_half(image, batch, width, steps, &mut half)?;
            logits.clear();
            logits.try_reserve(half.len()).map_err(|e| e.to_string())?;
            // SAFETY: the two disjoint buffers have space for every scalar.
            unsafe {
                sokol_coreml_widen(half.as_ptr(), half.len(), logits.as_mut_ptr());
                logits.set_len(half.len());
            }
            return Ok(());
        }
        // SAFETY: the bridge widens packed FP16 scores in the scoped read.
        // Every returned four-byte pattern is valid in a float buffer.
        unsafe { self.predict_into(image, batch, width, steps, logits) }
    }

    pub(crate) fn lanes(&self) -> usize {
        // SAFETY: the model is live and validated. Zero denotes the original input.
        unsafe { sokol_coreml_lanes(self.0.as_ptr()) }
    }

    pub(crate) fn widths(&self) -> u64 {
        // SAFETY: this reads immutable input dimensions validated at open.
        unsafe { sokol_coreml_row_widths(self.0.as_ptr()) }
    }

    pub(crate) fn half(&self) -> bool {
        // SAFETY: the retained model is live and serialized by its caller.
        unsafe { sokol_coreml_half(self.0.as_ptr()) }
    }

    pub(crate) fn predict_half(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        steps: usize,
        half: &mut Vec<u16>,
    ) -> Result<(), String> {
        // SAFETY: the FP16 buffer holds raw u16 bit patterns.
        unsafe { self.predict_into(image, batch, width, steps, half) }
    }

    pub(crate) fn predict_tokens(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        output: &mut Vec<Token>,
    ) -> Result<(), String> {
        // SAFETY: the C bridge writes one repr(C) Token per time step.
        unsafe { self.predict_into(image, batch, width, width / STRIDE, output) }
    }

    // SAFETY: T must be f32, u16 or Token. The native bridge independently
    // verifies agreement with the model's declared output precision.
    unsafe fn predict_into<T: Copy>(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        steps: usize,
        logits: &mut Vec<T>,
    ) -> Result<(), String> {
        const {
            assert!(matches!(size_of::<T>(), 2 | 4 | 8));
        }
        logits.clear();
        if batch == 0
            || width == 0
            || steps == 0
            || H == 0
            || C == 0
            || batch
                .checked_mul(H)
                .and_then(|n| n.checked_mul(width))
                .and_then(|n| {
                    n.checked_add(if self.widths() != 0 {
                        width
                    } else {
                        768 * self.lanes()
                    })
                })
                != Some(image.len())
        {
            return Err(format!(
                "Invalid Core ML input [{batch},1,{H},{width}] with {} pixels",
                image.len()
            ));
        }
        let tokens = size_of::<T>() == 8;
        let count = batch
            .checked_mul(steps)
            .and_then(|n| n.checked_mul(if tokens { 1 } else { C }))
            .ok_or("Core ML output size overflow")?;
        logits.try_reserve(count).map_err(|err| err.to_string())?;
        let mut error = [0; 1024];
        // SAFETY: image length and output capacity are checked above. The native
        // call borrows both buffers and fills all count elements on success.
        unsafe {
            if !sokol_coreml_predict_typed(
                self.0.as_ptr(),
                image.as_ptr(),
                image.len(),
                batch,
                H,
                width,
                logits.as_mut_ptr().cast(),
                size_of::<T>() == 2 || tokens,
                tokens,
                steps,
                C,
                error.as_mut_ptr(),
                error.len(),
            ) {
                return Err(format!(
                    "Core ML prediction [{batch},1,{H},{width}] failed: {}",
                    text(&error)
                ));
            }
            logits.set_len(count);
        }
        Ok(())
    }
}

pub(crate) fn half_peaks(data: &[u16], classes: usize, peaks: &mut Vec<f32>) -> Result<(), String> {
    if classes == 0 || !classes.is_multiple_of(32) || !data.len().is_multiple_of(classes) {
        return Err("Unsupported Sokol FP16 output shape".into());
    }
    peaks.resize(data.len() / classes, 0.);
    // SAFETY: data contains exactly one full row per writable, non-aliasing peak.
    if !unsafe { sokol_coreml_peaks(data.as_ptr(), peaks.len(), classes, peaks.as_mut_ptr()) } {
        return Err("Sokol script produced non-finite logits".into());
    }
    Ok(())
}

pub(crate) fn half_token(row: &[u16], top: f32) -> Option<(usize, f32)> {
    assert!(!row.is_empty() && row.len().is_multiple_of(32));
    let mut confidence = 0.;
    // SAFETY: the C loop reads full groups of 32 and writes a single confidence.
    let index = unsafe { sokol_coreml_token(row.as_ptr(), row.len(), top, &mut confidence) };
    (index != 0).then_some((index, confidence))
}

fn max_pitch(widths: u64) -> usize {
    64 * (widths.ilog2() as usize)
}

fn pitch_for(widths: u64, required: usize) -> usize {
    let choices = widths & (u64::MAX << required.min(max_pitch(widths)).div_ceil(64));
    64 * choices.trailing_zeros() as usize
}

// One extra row supplies the two barrier masks. The largest shape always
// fits a 1024-column window. Keep smaller launches for the final strips.
pub(crate) fn pack<'a>(
    lanes: usize,
    widths: u64,
    rows: impl Iterator<Item = &'a crate::preprocess::Prepared> + Clone,
    input: &mut Vec<f32>,
) -> (Vec<usize>, usize) {
    if widths == 0 {
        return (pack_strips(lanes, rows, input), 1024);
    }
    // A selected logit is centered at most at width-4. Its input radius
    // of 61 reaches through width+57, leaving room for the zero barrier.
    let span = |width: usize| (width + 60).min(1024);
    let mut total = 0;
    let limit = max_pitch(widths);
    for row in rows.clone() {
        total += span(row.width);
        if total >= limit {
            break;
        }
    }
    let pitch = pitch_for(widths, total);
    input.clear();
    input.reserve((HEIGHT + 1) * pitch);
    input.resize(HEIGHT * pitch, -1.);
    input.resize((HEIGHT + 1) * pitch, 1.);
    let (image, barriers) = input.split_at_mut(HEIGHT * pitch);
    let mut offsets = Vec::new();
    let mut x = 0;
    for row in rows {
        let n = span(row.width);
        if x + n > pitch {
            break;
        }
        offsets.push(x / STRIDE);
        if x != 0 {
            barriers[x - 1] = 0.;
        }
        for (src, dst) in row
            .data
            .chunks_exact(row.width)
            .zip(image.chunks_exact_mut(pitch))
        {
            if x != 0 {
                dst[x - 1] = 0.;
            }
            dst[x..x + row.width].copy_from_slice(src);
        }
        x += n;
        if n == 1024 && x < pitch {
            // Recreate the right edge of a full 1024-column window.
            // These cells suppress the next hidden column at each stride.
            barriers[x + 1] = 0.;
            barriers[x + 3] = 0.;
            x += STRIDE;
        }
    }
    (offsets, pitch)
}

// Group independent normalized strips in a fixed-width tensor. The horizontal
// receptive field is 123 pixels. Keep the 64 columns of right context used
// in the original network and mask the nearest hidden column at each stride
// to restore zero padding on the left of the next strip.
fn pack_strips<'a>(
    lanes: usize,
    rows: impl Iterator<Item = &'a crate::preprocess::Prepared>,
    input: &mut Vec<f32>,
) -> Vec<usize> {
    debug_assert!((1..=4).contains(&lanes));
    let n = lanes * HEIGHT * 1024;
    input.clear();
    input.reserve(n + lanes * 768);
    input.resize(n, -1.);
    input.resize(n + lanes * 768, 1.);
    let (image, masks) = input.split_at_mut(n);
    let (m2, m4) = masks.split_at_mut(lanes * 512);
    let mut used = [0usize; 4];
    let mut offsets = Vec::new();
    for row in rows {
        debug_assert!(row.width <= 1024 && row.width.is_multiple_of(STRIDE));
        let span = (row.width + 64).min(1024);
        let Some(lane) = used[..lanes].iter().position(|&x| x + span <= 1024) else {
            break;
        };
        let x = used[lane];
        used[lane] += span;
        offsets.push(lane * 256 + x / 4);
        let line = &mut image[lane * HEIGHT * 1024..][..HEIGHT * 1024];
        if x > 0 {
            m2[lane * 512 + x / 2 - 1] = 0.;
            m4[lane * 256 + x / 4 - 1] = 0.;
        }
        for (src, dst) in row
            .data
            .chunks_exact(row.width)
            .zip(line.as_chunks_mut::<1024>().0.iter_mut())
        {
            if x > 0 {
                dst[x - 1] = 0.;
            }
            dst[x..x + row.width].copy_from_slice(src);
        }
    }
    offsets
}

struct Slot {
    model: Model,
    shape: (usize, usize),
    age: u8,
}

// Keep the calibration shapes and every single-row width available.
// A shape change on a loaded model can trigger a new specialization
// and increase the process footprint even if the buffer sizes match.
#[cfg(target_arch = "aarch64")]
const SHAPES: [(usize, usize); 8] = [
    (1, 256),
    (1, 512),
    (1, 1024),
    (8, 256),
    (8, 512),
    (16, 256),
    (4, 1024),
    (16, 512),
];

/// Plan the first batch of a nonempty run sorted by increasing strip width.
/// Return the rows consumed, padded row count and padded strip width.
#[cfg(target_arch = "aarch64")]
pub(crate) fn plan_batch<T>(rows: &[T], needed: impl Fn(&T) -> usize) -> (usize, usize, usize) {
    // Look ahead through one page of prepared rows. A long line can straddle
    // this boundary, so leave the rest for the next invocation.
    const LOOKAHEAD: usize = 64;
    let rows = &rows[..rows.len().min(LOOKAHEAD)];
    let short = rows.partition_point(|r| needed(r) <= 256);
    let medium = rows.partition_point(|r| needed(r) <= 512);

    // Score padding, per-row setup, and launch overhead in equivalent strip
    // pixels. On M4 a launch costs roughly six narrow rows. Minimize the
    // complete suffix cost so a partial batch can share space with wider rows.
    let mut costs = [usize::MAX; LOOKAHEAD + 1];
    costs[rows.len()] = 0;
    let mut next = (0, 0, 0);
    for start in (0..rows.len()).rev() {
        for (count, width) in SHAPES {
            let limit = match width {
                256 => short,
                512 => medium,
                _ => rows.len(),
            };
            let end = limit.min(start + count);
            if end <= start {
                continue;
            }
            let cost = 1536 + count * (width + 64) + costs[end];
            if cost < costs[start] {
                costs[start] = cost;
                if start == 0 {
                    next = (end, count, width);
                }
            }
        }
    }
    next
}

/// A reusable recognizer. Each Core ML instance specializes to its latest input
/// shape. Retaining a few instances avoids re-specializing on each line group.
pub struct CoreMl {
    pub(crate) lanes: usize,
    pub(crate) widths: u64,
    path: CString,
    compute: Compute,
    models: Mutex<Vec<Slot>>,
}

impl CoreMl {
    /// Load a portable .mlpackage or an already compiled local .mlmodelc directory.
    /// Keep a supplied .mlmodelc immutable for the lifetime of this recognizer.
    pub fn load(model: &Path, compute: Compute) -> Result<Self, String> {
        let path = match model.extension().and_then(OsStr::to_str) {
            Some("mlpackage") => compiled_model(model)?,
            Some("mlmodelc") => model
                .canonicalize()
                .map_err(|e| format!("{}: {e}", model.display()))?,
            _ => {
                return Err(format!(
                    "Expected .mlpackage or .mlmodelc at {}",
                    model.display()
                ));
            }
        };
        let path = c_path(&path)?;
        let model = Model::open(&path, compute, ALPHABET_JSON)?;
        Ok(Self {
            path,
            compute,
            lanes: model.lanes(),
            widths: model.widths(),
            models: Mutex::new(vec![Slot {
                model,
                shape: (0, 0),
                age: 0,
            }]),
        })
    }

    fn select<'a>(
        &self,
        slots: &'a mut Vec<Slot>,
        shape: (usize, usize),
    ) -> Result<&'a Model, String> {
        let limit = match self.compute {
            #[cfg(target_arch = "aarch64")]
            Compute::All | Compute::CpuNeuralEngine => SHAPES.len(),
            _ => 4,
        };
        for slot in slots.iter_mut() {
            slot.age = slot.age.saturating_add(1);
        }
        let index = if let Some(i) = slots
            .iter()
            .position(|s| s.shape == shape || s.shape == (0, 0))
        {
            i
        } else if slots.len() < limit {
            slots.push(Slot {
                model: Model::open(&self.path, self.compute, ALPHABET_JSON)?,
                shape,
                age: 0,
            });
            slots.len() - 1
        } else {
            // Reserve the last slot for one-off shapes while the other shapes
            // are hot. A pure LRU can miss on every call in a rotation.
            slots[..limit - 1]
                .iter()
                .position(|s| s.age >= (2 * limit) as u8)
                .unwrap_or(limit - 1)
        };
        slots[index].shape = shape;
        slots[index].age = 0;
        Ok(&slots[index].model)
    }

    // Calibration and Auto reopen compare decoded labels on ordinary fixed
    // probe tensors. Match the probe's original image boundary at every layer.
    fn predict_probes(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        if width == 0 || width > 1024 || batch == 0 {
            return Err("Invalid Core ML probe dimensions".into());
        }
        if self.widths != 0 {
            // Probes end at a hard zero boundary rather than a strip's
            // trailing background. Disable the first hidden column outside
            // each probe and separate adjacent inputs by one output step.
            let span = width + STRIDE;
            let per_call = (max_pitch(self.widths) + STRIDE) / span;
            let mut data = Vec::new();
            let mut output = Vec::new();
            logits.clear();
            for chunk in image.chunks(per_call * HEIGHT * width) {
                let n = chunk.len() / (HEIGHT * width);
                let pitch = pitch_for(self.widths, n * span - STRIDE);
                data.clear();
                data.resize((HEIGHT + 1) * pitch, 0.);
                let (pixels, masks) = data.split_at_mut(HEIGHT * pitch);
                for (i, strip) in chunk.chunks_exact(HEIGHT * width).enumerate() {
                    let x = i * span;
                    masks[x..x + width].fill(1.);
                    for (src, dst) in strip
                        .chunks_exact(width)
                        .zip(pixels.chunks_exact_mut(pitch))
                    {
                        dst[x..x + width].copy_from_slice(src);
                    }
                }
                self.predict(&data, 1, pitch, &mut output)?;
                for i in 0..n {
                    let x = i * span / STRIDE * CLASSES;
                    logits.extend_from_slice(&output[x..x + width / STRIDE * CLASSES]);
                }
            }
            return Ok(());
        }
        let lanes = self.lanes;
        let mut data = vec![0.; lanes * (HEIGHT * 1024 + 768)];
        let mut output = Vec::new();
        logits.clear();
        for strips in image.chunks(lanes * HEIGHT * width) {
            let count = strips.len() / (HEIGHT * width);
            let (pixels, masks) = data.split_at_mut(lanes * HEIGHT * 1024);
            let (m2, m4) = masks.split_at_mut(lanes * 512);
            for (dst, src) in pixels
                .as_chunks_mut::<1024>()
                .0
                .iter_mut()
                .zip(strips.chunks_exact(width))
            {
                dst[..width].copy_from_slice(src);
            }
            for mask in m2.as_chunks_mut::<512>().0 {
                mask[..width / 2].fill(1.);
            }
            for mask in m4.as_chunks_mut::<256>().0 {
                mask[..width / 4].fill(1.);
            }
            self.predict(&data, lanes, 1024, &mut output)?;
            for row in output.as_chunks::<{ 256 * CLASSES }>().0.iter().take(count) {
                logits.extend_from_slice(&row[..width / STRIDE * CLASSES]);
            }
        }
        Ok(())
    }

    /// Convert one contiguous [B,1,32,W] batch in [-1,1] to [B,W/4,CLASSES].
    /// The caller can reuse the output allocation across batches.
    pub fn predict(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        if !width.is_multiple_of(STRIDE) {
            logits.clear();
            return Err(format!("Invalid Core ML strip width {width}"));
        }
        if self.lanes != 0
            && batch.checked_mul(HEIGHT).and_then(|n| n.checked_mul(width)) == Some(image.len())
        {
            return self.predict_probes(image, batch, width, logits);
        }
        let mut slots = self
            .models
            .lock()
            .map_err(|_| "Core ML model lock poisoned")?;
        let model = self.select(&mut slots, (batch, width))?;
        model.predict(image, batch, width, width / STRIDE, logits)
    }
}

/// Private user cache. Foundation resolves the correct directory in a sandbox too.
pub fn cache_root() -> Result<PathBuf, String> {
    cache_environment().map(|(root, _)| root)
}

pub(crate) fn cache_environment() -> Result<(PathBuf, String), String> {
    let (mut path, mut build, mut error) = ([0; 4096], [0; 128], [0; 1024]);
    // SAFETY: buffer lengths match the capacities advertised to Foundation.
    let ok = unsafe {
        sokol_coreml_environment(
            path.as_mut_ptr(),
            path.len(),
            build.as_mut_ptr(),
            build.len(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if !ok {
        return Err(format!("Cannot locate Core ML cache: {}", text(&error)));
    }
    let base = CStr::from_bytes_until_nul(&path).map_err(|err| err.to_string())?;
    let root = Path::new(OsStr::from_bytes(base.to_bytes())).join("sokol-ocr");
    if let Err(err) = fs::DirBuilder::new().mode(0o700).create(&root)
        && err.kind() != io::ErrorKind::AlreadyExists
    {
        return Err(format!("Cannot create {}: {err}", root.display()));
    }
    let info = root.symlink_metadata().map_err(|err| err.to_string())?;
    // SAFETY: geteuid takes no arguments and returns Darwin's effective uid_t.
    if !info.is_dir() || info.uid() != unsafe { geteuid() } || info.mode() & 0o077 != 0 {
        return Err(format!(
            "Expected a private user-owned directory at {}",
            root.display()
        ));
    }
    Ok((root, text(&build)))
}

// Hash names, lengths and contents in a stable order. Never follow symlinks
// when validating either a package or the local compiler's output.
fn hash_tree(path: &Path, digest: &mut Sha256) -> io::Result<()> {
    let info = path.symlink_metadata()?;
    if info.is_file() {
        digest.update(b"F");
        digest.update(info.len().to_le_bytes());
        io::copy(&mut File::open(path)?, digest)?;
    } else if info.is_dir() {
        let mut entries = path.read_dir()?.collect::<io::Result<Vec<_>>>()?;
        entries.sort_unstable_by_key(|e| e.file_name());
        digest.update(b"D");
        digest.update(entries.len().to_le_bytes());
        for entry in entries {
            let name = entry.file_name();
            digest.update(name.len().to_le_bytes());
            digest.update(name.as_bytes());
            hash_tree(&entry.path(), digest)?;
        }
    } else {
        return Err(io::Error::other(format!(
            "Unsupported model entry {}",
            path.display()
        )));
    }
    Ok(())
}

fn checksum(path: &Path, mut digest: Sha256) -> io::Result<String> {
    hash_tree(path, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn discard_cache_entry(path: &Path) -> io::Result<()> {
    match path.symlink_metadata() {
        Ok(info) if info.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err),
    }
}

pub(crate) fn compiled_model(source: &Path) -> Result<PathBuf, String> {
    let (root, build) = cache_environment()?;
    let platform =
        Sha256::new().chain_update(format!("sokol-v1-{}-{build}", std::env::consts::ARCH));
    let source_key = || {
        checksum(source, platform.clone())
            .map_err(|err| format!("Cannot hash {}: {err}", source.display()))
    };
    let key = source_key()?;
    let entry = root.join(format!("compiled-{key}"));
    let artifact = entry.join("model.mlmodelc");
    let io_err = |err| format!("Core ML cache {}: {err}", root.display());

    // A CLI and an app may start simultaneously. Lock across processes, then
    // publish a complete directory by rename, so interrupted builds are harmless.
    let lock = File::open(&root).map_err(io_err)?;
    lock.lock().map_err(io_err)?;
    if entry.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        let digest = entry.join("digest");
        if digest
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == 64)
            && let Ok(expected) = fs::read_to_string(digest)
            && checksum(&artifact, Sha256::new()).is_ok_and(|actual| actual == expected)
        {
            return Ok(artifact);
        }
    }
    let stage = root.join(".compile-partial");
    discard_cache_entry(&stage).map_err(io_err)?;
    fs::DirBuilder::new()
        .mode(0o700)
        .create(&stage)
        .map_err(io_err)?;
    let tmp = stage.join("model.mlmodelc");
    let src = c_path(source)?;
    let dst = c_path(&tmp)?;
    let mut error = [0; 1024];
    // SAFETY: paths are NUL-terminated and valid through this synchronous call.
    if !unsafe {
        sokol_coreml_compile(
            src.as_ptr().cast(),
            dst.as_ptr().cast(),
            error.as_mut_ptr(),
            error.len(),
        )
    } {
        return Err(format!(
            "Cannot compile {}: {}",
            source.display(),
            text(&error)
        ));
    }
    if source_key()? != key {
        return Err(format!(
            "Model changed during compilation: {}",
            source.display()
        ));
    }
    let digest = checksum(&tmp, Sha256::new()).map_err(io_err)?;
    fs::write(stage.join("digest"), digest).map_err(io_err)?;
    discard_cache_entry(&entry).map_err(io_err)?;
    fs::rename(stage, entry).map_err(io_err)?;
    Ok(artifact)
}
