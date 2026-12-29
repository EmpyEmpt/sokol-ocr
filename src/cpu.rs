//! Sokol's fixed 19-layer CNN. We keep NHWC activations so each convolution
//! can multiply contiguous image patches by the same OHWI weights as Metal.

use crate::ALPHABET;
use std::{borrow::Cow, sync::Mutex, thread};

pub(crate) mod matmul;
use matmul::matmul;

const HEADER: usize = 32;
const CLASSES: usize = ALPHABET.len();

#[derive(Clone, Copy)]
enum Kernel {
    Spatial(usize, usize), // 3x3 with vertical and horizontal strides
    Collapse,              // 2x1, combine the last two rows
    Context,               // 1x3
    Classify,              // 1x1, no activation
}

impl Kernel {
    fn area(self) -> usize {
        match self {
            Self::Spatial(..) => 9,
            Self::Collapse => 2,
            Self::Context => 3,
            Self::Classify => 1,
        }
    }
}

use Kernel::*;

// (input channels, output channels, operation, add residual).
// Every residual spans two convolutions, so its input is still in the
// destination buffer when the second convolution runs.
const GRAPH: [(usize, usize, Kernel, bool); 19] = [
    (1, 32, Spatial(2, 2), false),
    (32, 32, Spatial(1, 1), false),
    (32, 64, Spatial(2, 2), false),
    (64, 64, Spatial(1, 1), false),
    (64, 64, Spatial(1, 1), true),
    (64, 96, Spatial(2, 1), false),
    (96, 96, Spatial(1, 1), false),
    (96, 96, Spatial(1, 1), true),
    (96, 128, Spatial(2, 1), false),
    (128, 160, Collapse, false),
    (160, 160, Context, false),
    (160, 160, Context, true),
    (160, 160, Context, false),
    (160, 160, Context, true),
    (160, 160, Context, false),
    (160, 160, Context, true),
    (160, 160, Context, false),
    (160, 160, Context, true),
    (160, CLASSES, Classify, false),
];

/// Check all offsets before either backend reads the model. The step at
/// offset 20 is informational. The CTC blank is an empty string on disk.
pub(crate) fn validate(data: &[u8]) -> Result<(), String> {
    let len = GRAPH
        .iter()
        .map(|&(i, o, op, _)| (i * op.area() + 1) * o * 4)
        .sum::<usize>();
    if data.len() != HEADER + len || &data[..8] != b"SOKOLCNN" {
        return Err("Invalid Sokol model format or length".into());
    }
    let words = data[..HEADER].as_chunks::<4>().0;
    let word = |offset: usize| u32::from_le_bytes(words[offset / 4]);
    if word(8) != 1 || word(12) != GRAPH.len() as u32 {
        return Err("Unsupported Sokol model architecture".into());
    }
    let alphabet = ALPHABET[1..].iter().collect::<String>();
    if word(16) != CLASSES as u32 || word(24) != crc32fast::hash(alphabet.as_bytes()) {
        return Err("Sokol model alphabet does not match the decoder".into());
    }
    let payload = &data[HEADER..];
    // Avoid a branch per weight. The full reduction lets the compiler
    // check several floats at a time without weakening the finite check.
    if word(28) != crc32fast::hash(payload)
        || floats(payload).fold(false, |bad, x| bad | !x.is_finite())
    {
        return Err("Corrupt Sokol model parameters".into());
    }
    Ok(())
}

fn floats(data: &[u8]) -> impl Iterator<Item = f32> + '_ {
    data.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
}

pub struct Cpu {
    params: Cow<'static, [f32]>,
    workers: usize,
}

impl Cpu {
    fn new(params: Cow<'static, [f32]>) -> Self {
        Self {
            params,
            workers: thread::available_parallelism().map_or(1, |n| n.get().min(4)),
        }
    }

    pub fn embedded(data: &'static [u8]) -> Result<Self, String> {
        validate(data)?;
        let payload = &data[HEADER..];
        if cfg!(target_endian = "little") {
            // SAFETY: all bit patterns are valid f32 values. align_to checks
            // alignment and the immutable bytes have static lifetime.
            let (prefix, params, suffix) = unsafe { payload.align_to::<f32>() };
            if prefix.is_empty() && suffix.is_empty() {
                return Ok(Self::new(Cow::Borrowed(params)));
            }
        }
        Ok(Self::new(Cow::Owned(floats(payload).collect())))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        validate(data)?;
        Ok(Self::new(Cow::Owned(floats(&data[HEADER..]).collect())))
    }

    const ACTIVATION: usize = 16 * 32 / 2;
    // The full-size feature maps only coexist at 32 channels. A packed
    // horizontal row then needs 3*32*(width/2) values. Later layers can
    // borrow the spare suffix as their spatial resolution drops.
    const PAGE_COLUMNS: usize = Self::ACTIVATION * 2 + 3 * 32 / 2;
    #[cfg(feature = "cli")]
    pub(crate) const PAGE_SCRATCH: usize = Self::PAGE_COLUMNS * 1024;

    /// Input [B,1,32,W], output [B,W/4,classes].
    pub fn predict(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.predict_with_scratch(image, batch, width, logits, None)
    }

    pub(crate) fn predict_with_scratch(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        logits: &mut Vec<f32>,
        scratch: Option<&mut [f32]>,
    ) -> Result<(), String> {
        if !(1..=16).contains(&batch)
            || !(4..=1024).contains(&width)
            || !width.is_multiple_of(4)
            || image.len() != batch * 32 * width
        {
            return Err(format!(
                "Invalid Sokol input shape [{batch},1,32,{width}] for {} pixels",
                image.len()
            ));
        }
        let line = width / 4 * CLASSES;
        logits.resize(batch * line, 0.0);

        if let Some(page) = scratch {
            // One page owns the arena, including any overlapping windows
            // of a long line. Never retain it on the process-wide model.
            let (a, b) = page[..width * Self::PAGE_COLUMNS].split_at_mut(width * Self::ACTIVATION);
            self.layers::<true>(image, width, logits, a, b, &mut []);
            return Ok(());
        }

        // A shared Engine can be called concurrently. Let only one batch
        // recruit extra threads so concurrent callers never queue for them.
        static PARALLEL: Mutex<()> = Mutex::new(());
        if batch > 1
            && self.workers > 1
            && let Ok(_permit) = PARALLEL.try_lock()
        {
            let span = batch.div_ceil(self.workers);
            let finished = thread::scope(|scope| {
                let (local, rest) = image.split_at(span * 32 * width);
                let (out, others) = logits.split_at_mut(span * line);
                for (src, dst) in rest
                    .chunks(span * 32 * width)
                    .zip(others.chunks_mut(span * line))
                {
                    if thread::Builder::new()
                        .spawn_scoped(scope, move || self.run(src, width, dst))
                        .is_err()
                    {
                        // The scope joins any workers already started. Redo
                        // the batch locally if the OS denied a thread.
                        return false;
                    }
                }
                self.run(local, width, out);
                true
            });
            if finished {
                return Ok(());
            }
        }
        self.run(image, width, logits);
        Ok(())
    }

    fn run(&self, image: &[f32], width: usize, logits: &mut [f32]) {
        // The largest activation is 16 x (width/2) x 32. Tile patches
        // at whole output rows to bound temporary storage to 1 MiB.
        let max = width * Self::ACTIVATION;
        let mut a = vec![0.0; max];
        let mut b = vec![0.0; max];
        let mut patches = vec![0.0; (max * 9).min(256 * 1024)];
        self.layers::<false>(image, width, logits, &mut a, &mut b, &mut patches);
    }

    fn layers<'a, const COMPACT: bool>(
        &self,
        image: &[f32],
        width: usize,
        logits: &mut [f32],
        mut a: &'a mut [f32],
        mut b: &'a mut [f32],
        patches: &mut [f32],
    ) {
        let line = width / 4 * CLASSES;
        for (src, dst) in image
            .chunks_exact(32 * width)
            .zip(logits.chunks_exact_mut(line))
        {
            let (mut h, mut w) = (32, width);
            let mut params = &self.params[..];
            for (index, (ic, oc, op, add)) in GRAPH.iter().copied().enumerate() {
                let k = op.area() * ic;
                let (weights, tail) = params.split_at(k * oc);
                let (bias, tail) = tail.split_at(oc);
                params = tail;
                let (active, input_tail) = a.split_at_mut(if index == 0 { 0 } else { h * w * ic });
                let input = if index == 0 { src } else { &*active };
                let (oh, ow) = match op {
                    Spatial(sy, sx) => (h / sy, w / sx),
                    Collapse => (1, w),
                    Context | Classify => (h, w),
                };
                if matches!(op, Classify) {
                    matmul(input, weights, dst, k, oc, false);
                    for row in dst.chunks_exact_mut(oc) {
                        for (x, v) in row.iter_mut().zip(bias) {
                            *x += v;
                        }
                    }
                    break;
                }
                let (output, output_tail) = b.split_at_mut(oh * ow * oc);
                // Only compact CPU reads alias patch storage with unused
                // suffixes. The 96→128 downsample has the largest row
                // (216*width). Its output occupies just 64*width values
                // at the front of the second, larger buffer. A residual
                // skip always has the shape of the active prefix.
                let patches = if COMPACT {
                    let free = if input_tail.len() > output_tail.len() {
                        input_tail
                    } else {
                        output_tail
                    };
                    let n = free.len().min(width * 216);
                    &mut free[..n]
                } else {
                    &mut *patches
                };
                if matches!(op, Spatial(1, 1)) {
                    if !add {
                        output.fill(0.0);
                    }
                    let project = match ic {
                        32 => spatial_rows::<32>,
                        64 => spatial_rows::<64>,
                        96 => spatial_rows::<96>,
                        _ => unreachable!(),
                    };
                    project(input, w, weights, output, patches);
                } else {
                    let rows = patches.len() / (ow * k);
                    for (tile, out) in output.chunks_mut(rows * ow * oc).enumerate() {
                        let cols = &mut patches[..out.len() / oc * k];
                        match op {
                            Spatial(sy, sx) => {
                                let y = tile * rows * sy;
                                match ic {
                                    1 => spatial::<1>(input, w, y, sy, sx, cols),
                                    32 => spatial::<32>(input, w, y, sy, sx, cols),
                                    64 => spatial::<64>(input, w, y, sy, sx, cols),
                                    96 => spatial::<96>(input, w, y, sy, sx, cols),
                                    _ => unreachable!(),
                                }
                            }
                            Collapse => {
                                for (x, patch) in
                                    cols.as_chunks_mut::<256>().0.iter_mut().enumerate()
                                {
                                    patch[..128].copy_from_slice(&input[x * 128..][..128]);
                                    patch[128..].copy_from_slice(&input[(w + x) * 128..][..128]);
                                }
                            }
                            Context => {
                                for (x, patch) in
                                    cols.as_chunks_mut::<480>().0.iter_mut().enumerate()
                                {
                                    horizontal::<160>(input, x, patch);
                                }
                            }
                            Classify => unreachable!(),
                        }
                        matmul(cols, weights, out, k, oc, add);
                    }
                }
                for row in output.chunks_exact_mut(oc) {
                    for (x, v) in row.iter_mut().zip(bias) {
                        *x = (*x + v).max(0.0);
                    }
                }
                std::mem::swap(&mut a, &mut b);
                (h, w) = (oh, ow);
            }
        }
    }
}

// A stride-one 3x3 convolution reuses each horizontal patch three
// times. Pack it once, then add its contributions to the neighboring
// output rows in kernel order. All these layers keep the same channels.
fn spatial_rows<const C: usize>(
    input: &[f32],
    w: usize,
    weights: &[f32],
    output: &mut [f32],
    patches: &mut [f32],
) {
    let line = w * C;
    let height = input.len() / line;
    let rows = patches.len() / (3 * line);
    for (tile, src) in input.chunks(rows * line).enumerate() {
        let y = tile * rows;
        let count = src.len() / line;
        let packed = &mut patches[..src.len() * 3];
        for (row, dst) in src
            .chunks_exact(line)
            .zip(packed.chunks_exact_mut(3 * line))
        {
            for (x, patch) in dst.chunks_exact_mut(3 * C).enumerate() {
                horizontal::<C>(row, x, patch);
            }
        }
        // Input row i contributes to output row i + 1 - ky. Clip only
        // at image borders. Neighboring tiles share output rows.
        for ky in 0..3 {
            let from = usize::from(ky == 2 && y == 0);
            let end = count - usize::from(ky == 0 && y + count == height);
            if from == end {
                continue;
            }
            let start = y + from + 1 - ky;
            let cols = &packed[from * 3 * line..end * 3 * line];
            let out = &mut output[start * line..(start + end - from) * line];
            matmul::strided(cols, &weights[ky * 3 * C..], out, 3 * C, C, 9 * C, true);
        }
    }
}

fn spatial<const C: usize>(
    input: &[f32],
    w: usize,
    y0: usize,
    sy: usize,
    sx: usize,
    cols: &mut [f32],
) {
    let stride = w * C;
    for (dy, dst) in cols.chunks_exact_mut(w / sx * 9 * C).enumerate() {
        let start = (y0 + dy * sy) * stride;
        let middle = &input[start..start + stride];
        let top = start.checked_sub(stride).map(|i| &input[i..start]);
        let bottom = input.get(start + stride..start + 2 * stride);
        for (x, patch) in dst.chunks_exact_mut(9 * C).enumerate() {
            let (upper, rest) = patch.split_at_mut(3 * C);
            let (center, lower) = rest.split_at_mut(3 * C);
            if let Some(row) = top {
                horizontal::<C>(row, x * sx, upper);
            } else {
                upper.fill(0.0);
            }
            horizontal::<C>(middle, x * sx, center);
            if let Some(row) = bottom {
                horizontal::<C>(row, x * sx, lower);
            } else {
                lower.fill(0.0);
            }
        }
    }
}

#[inline(always)]
fn horizontal<const C: usize>(row: &[f32], x: usize, dst: &mut [f32]) {
    if x == 0 || (x + 1) * C == row.len() {
        // Zero-padding, including the case where the row is one pixel wide.
        let from = x.saturating_sub(1) * C;
        let upto = ((x + 2) * C).min(row.len());
        let offset = if x == 0 { C } else { 0 };
        dst.fill(0.0);
        dst[offset..offset + upto - from].copy_from_slice(&row[from..upto]);
    } else {
        dst.copy_from_slice(&row[(x - 1) * C..(x + 2) * C]);
    }
}
