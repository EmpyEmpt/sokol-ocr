//! Sokol CTC readers for Indic, right-to-left and East Asian scripts. Each optional
//! reader is selected only from a directory explicitly supplied by the caller.

use crate::{
    Compute, Frame, Line, Profile, Rect, coreml, decode,
    engine::MAX_LINES,
    incremental,
    preprocess::{self, Prepared},
};
use std::{
    collections::{BTreeMap, btree_map::Entry},
    ffi::CString,
    path::Path,
    sync::Mutex,
    time::Instant,
};

const HEIGHT: usize = coreml::HEIGHT;
const STRIDE: usize = coreml::STRIDE;

mod indic_labels {
    include!(concat!(env!("OUT_DIR"), "/indic.rs"));
}
mod rtl_labels {
    include!(concat!(env!("OUT_DIR"), "/rtl.rs"));
}
mod extended_labels {
    include!(concat!(env!("OUT_DIR"), "/han16.rs"));
}
mod cjk_labels {
    include!(concat!(env!("OUT_DIR"), "/cjk.rs"));
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Indic,
    Rtl,
    Cjk,
    Extended,
}

#[link(name = "icucore")]
unsafe extern "C" {
    fn sokol_world_read_order(src: *const u16, length: i32, dst: *mut u16, order: *mut i32)
    -> bool;
    fn sokol_world_dictionary(
        data: *const u8,
        len: usize,
        expected: *const u32,
        count: usize,
    ) -> bool;
}

impl Family {
    pub(crate) fn for_language(lang: &str) -> Option<Self> {
        match lang {
            "hi" | "bn" | "th" => Some(Self::Indic),
            "ar" | "he" => Some(Self::Rtl),
            "zh" | "ja" | "ko" => Some(Self::Cjk),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Indic => "sokol-indic",
            Self::Rtl => "sokol-rtl",
            Self::Cjk | Self::Extended => "sokol-cjk",
        }
    }
    fn is_cjk(self) -> bool {
        matches!(self, Self::Cjk | Self::Extended)
    }

    fn alphabet(self) -> &'static [char] {
        match self {
            Self::Indic => indic_labels::ALPHABET,
            Self::Rtl => rtl_labels::ALPHABET,
            Self::Cjk => cjk_labels::ALPHABET,
            Self::Extended => extended_labels::ALPHABET,
        }
    }

    pub(crate) fn installed(self, dir: &Path) -> Result<bool, String> {
        let name = self.name();
        let source = dir.join(format!("{name}.mlpackage"));
        let alphabet = dir.join(format!("{name}.json"));
        let present = |p: &Path| p.try_exists().map_err(|e| format!("{}: {e}", p.display()));
        if !present(&source)? && !present(&alphabet)? {
            return Ok(false);
        }
        if !source.is_dir() || !alphabet.is_file() {
            return Err(format!(
                "Install both {name}.mlpackage and {name}.json in {}",
                dir.display()
            ));
        }
        Ok(true)
    }
}

// Keep the output stride checked by the typed Core ML bridge. A package
// cannot change its number of output classes at prediction time.
enum Network {
    Compact(coreml::Model<HEIGHT, 448>),
    Cjk(coreml::Model<HEIGHT, { cjk_labels::ALPHABET.len() }>),
    Extended(coreml::Model<HEIGHT, { extended_labels::ALPHABET.len() }>),
}

pub(crate) struct Reader {
    compiled: CString,
    json: Vec<u8>,
    family: Family,
    compute: coreml::Compute,
    device: Compute,
    // Preserve each Core ML shape specialization across calls. The planner
    // uses a small fixed subset of the training export's enumerated shapes.
    networks: Mutex<BTreeMap<(usize, usize), Network>>,
    cjk_output: Mutex<Output>,
}

#[derive(Default)]
struct Output {
    logits: Vec<f32>,
    half: Vec<u16>,
    peaks: Vec<f32>,
    tokens: Vec<coreml::Token>,
}

impl Output {
    fn half_scores<const C: usize>(
        &mut self,
        model: &coreml::Model<HEIGHT, C>,
        input: &[f32],
        count: usize,
        width: usize,
    ) -> Result<(), String> {
        if model.lanes() != 0 {
            return model.predict_tokens(input, count, width, &mut self.tokens);
        }
        model.predict_half(input, count, width, width / STRIDE, &mut self.half)?;
        coreml::half_peaks(&self.half, C, &mut self.peaks)
    }
}

struct Row {
    rect: Rect,
    window: Prepared,
    group: Option<usize>,
}

// CJK produces 32 KiB of f32 logits per four columns. Limit each output
// tensor to 8 MiB while retaining the normal 64 columns of right context.
// Four common short rows can still share a launch without padding to 512.
fn cjk_batch(rows: &[Row]) -> (usize, usize, usize) {
    let short = rows
        .iter()
        .take(4)
        .take_while(|r| r.window.width + 64 <= 256)
        .count();
    if short >= 3 {
        return (short, 4, 256);
    }
    let width = (rows[0].window.width + 64)
        .clamp(256, 1024)
        .next_power_of_two();
    (1, 1, width)
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

impl Reader {
    fn network(&self) -> Result<Network, String> {
        match self.family {
            Family::Extended => {
                coreml::Model::open(&self.compiled, self.compute, &self.json).map(Network::Extended)
            }
            Family::Cjk => {
                coreml::Model::open(&self.compiled, self.compute, &self.json).map(Network::Cjk)
            }
            _ => {
                coreml::Model::open(&self.compiled, self.compute, &self.json).map(Network::Compact)
            }
        }
    }

    // Query the first model once and reuse it for the first actual shape.
    // Flexible models continue to specialize only on demand.
    fn layout(&self) -> Result<(usize, u64), String> {
        let mut nets = self
            .networks
            .lock()
            .map_err(|_| "Script model lock poisoned")?;
        if nets.is_empty() {
            nets.insert((0, 0), self.network()?);
        }
        Ok(
            match nets.values().next().ok_or("Missing Sokol script model")? {
                Network::Compact(m) => (m.lanes(), m.widths()),
                Network::Cjk(m) => (m.lanes(), m.widths()),
                Network::Extended(m) => (m.lanes(), m.widths()),
            },
        )
    }

    pub(crate) fn prepare_stream(&self) -> Result<(), String> {
        let (lanes, mut widths) = self.layout()?;
        if lanes == 0 {
            return Err("Preparing a stream requires packed readers".into());
        }
        let mut output = Output::default();
        if widths != 0 {
            // A variable-width specialist places its barriers in one extra
            // input row. Specialize each declared width before the first edit.
            while widths != 0 {
                let width = 64 * widths.trailing_zeros() as usize;
                let mut image = vec![-1.; (HEIGHT + 1) * width];
                image[HEIGHT * width..].fill(1.);
                self.predict(&image, 1, width, &mut output)?;
                widths &= widths - 1;
            }
            return Ok(());
        }
        // Native packs have fixed 1024-column lanes followed by two masks.
        let mut image = vec![-1.; lanes * (HEIGHT * 1024 + 768)];
        image[lanes * HEIGHT * 1024..].fill(1.);
        self.predict(&image, lanes, 1024, &mut output)
    }

    pub(crate) fn prepare(&self) -> Result<(), String> {
        self.network().map(drop)
    }

    pub(crate) fn open(dir: &Path, device: Compute, family: Family) -> Result<Self, String> {
        let (device, compute) = match device {
            Compute::Auto | Compute::CoreMl => (Compute::CoreMl, coreml::Compute::All),
            Compute::CoreMlCpu => (device, coreml::Compute::Cpu),
            Compute::CoreMlGpu => (device, coreml::Compute::CpuGpu),
            Compute::CoreMlNeural => (device, coreml::Compute::CpuNeuralEngine),
            _ => return Err("Sokol script requires a Core ML device".into()),
        };

        let name = family.name();
        let dictionary = dir.join(format!("{name}.json"));
        let limit = if family.is_cjk() { 16384 * 16 } else { 65536 };
        if dictionary.metadata().map_err(|e| e.to_string())?.len() > limit {
            return Err(format!("Unexpected dictionary size for {name}"));
        }
        let json = std::fs::read(&dictionary).map_err(|e| format!("{name}.json: {e}"))?;
        let matches = |which: Family| {
            let labels = which
                .alphabet()
                .iter()
                .map(|&ch| ch as u32)
                .collect::<Vec<_>>();
            // SAFETY: Both immutable buffers remain valid during this synchronous check.
            unsafe {
                sokol_world_dictionary(json.as_ptr(), json.len(), labels.as_ptr(), labels.len())
            }
        };
        // Validate the usual dictionary first. Extended packs keep the same
        // filename but the graph must also prove its precise output shape.
        let family = if matches(family) {
            family
        } else if family == Family::Cjk && matches(Family::Extended) {
            Family::Extended
        } else {
            return Err(format!("Unexpected label order in {name}.json"));
        };
        let compiled = coreml::c_path(&coreml::compiled_model(
            &dir.join(format!("{name}.mlpackage")),
        )?)?;
        Ok(Self {
            compiled,
            json,
            family,
            compute,
            device,
            networks: Mutex::new(BTreeMap::new()),
            cjk_output: Mutex::default(),
        })
    }

    fn predict(
        &self,
        input: &[f32],
        count: usize,
        width: usize,
        output: &mut Output,
    ) -> Result<(), String> {
        let row_shape = count == 1 && (128..=2048).contains(&width) && width.is_multiple_of(64);
        if !row_shape
            && !(matches!(count, 1 | 2 | 4 | 8 | 16)
                && matches!(width, 64 | 128 | 256 | 512 | 1024))
        {
            return Err(format!("Unsupported Sokol script batch {count} × {width}"));
        }
        {
            let mut networks = self
                .networks
                .lock()
                .map_err(|_| "Sokol script model lock poisoned")?;
            let key = (count, width);
            if let Some(first) = networks.remove(&(0, 0)) {
                networks.insert(key, first);
            }
            let model = match networks.entry(key) {
                Entry::Occupied(e) => e.into_mut(),
                // Opening verifies the complete ordered alphabet against the
                // package metadata before a prediction can be decoded.
                Entry::Vacant(e) => e.insert(self.network()?),
            };
            output.tokens.clear();
            output.half.clear();
            match model {
                // The native bridge requires fixed 1×1024 FP16 before this handle can open.
                Network::Extended(m) => {
                    return m.predict_tokens(input, count, width, &mut output.tokens);
                }
                Network::Compact(m) if m.half() => {
                    return output.half_scores(m, input, count, width);
                }
                Network::Cjk(m) if m.half() => return output.half_scores(m, input, count, width),
                Network::Compact(m) => {
                    m.predict(input, count, width, width / STRIDE, &mut output.logits)?
                }
                Network::Cjk(m) => {
                    m.predict(input, count, width, width / STRIDE, &mut output.logits)?
                }
            }
        }
        // Check the entire output, including padding. A broken export must not
        // turn a row of invalid logits into plausible text.
        if !output.logits.iter().fold(true, |ok, x| ok & x.is_finite()) {
            return Err("Sokol script produced non-finite logits".into());
        }
        Ok(())
    }

    pub(crate) fn regions_profile(
        &self,
        frame: Frame<'_>,
        regions: &[Rect],
        literal: bool,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        frame.validate()?;
        if regions.len() > MAX_LINES
            || regions.iter().any(|r| frame.crop(*r).is_none())
            || regions.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
        {
            return Err("Invalid or excessive Sokol script regions".into());
        }
        let mut stats = Profile {
            device: self.device,
            candidates: regions.len(),
            ..Profile::default()
        };
        let mut lines = Vec::with_capacity(regions.len());
        let mut input = Vec::new();
        // Every CJK prediction is synchronous. Reuse its large backing
        // buffer across calls, even if a different worker owns the next page.
        let mut local = Output::default();
        let mut shared;
        let output = if self.family.is_cjk() {
            shared = self
                .cjk_output
                .lock()
                .map_err(|_| "CJK output lock poisoned")?;
            &mut *shared
        } else {
            &mut local
        };
        let mut pending = regions.iter();
        let alphabet = self.family.alphabet();
        let classes = alphabet.len();
        let refine_cjk = self.family.is_cjk() && !literal;
        let (lanes, widths) = if regions.is_empty() {
            (0, 0)
        } else {
            self.layout()?
        };
        while pending.len() > 0 {
            let before = Instant::now();
            let mut rows = Vec::new();
            let mut groups = Vec::new();
            for &rect in pending.by_ref() {
                let windows = preprocess::prepare_parts(frame, rect, false);
                let group = (windows.len() > 1).then(|| {
                    let i = groups.len();
                    groups.push((rect, Vec::new()));
                    i
                });
                rows.extend(windows.into_iter().map(|window| Row {
                    rect,
                    window,
                    group,
                }));
                if rows.len() >= 32 {
                    break;
                }
            }
            stats.windows += rows.len();
            if stats.windows > 2 * MAX_LINES {
                return Err("Too many Sokol script windows".into());
            }
            rows.sort_unstable_by_key(|r| r.window.width);
            stats.prepare_us += elapsed(before);
            let mut rest = rows.as_slice();
            let mut keep = |decoded: Option<Line>, rect: Rect| {
                if let Some(mut line) = decoded
                    && line.confidence >= 0.5
                {
                    line.rect = rect;
                    lines.push(line);
                }
            };
            while !rest.is_empty() {
                let before = Instant::now();
                let (offsets, pitch) = if lanes > 0 {
                    coreml::pack(
                        lanes,
                        widths,
                        rest.iter().map(|row| &row.window),
                        &mut input,
                    )
                } else {
                    (Vec::new(), 0)
                };
                let (used, count, width) = if lanes > 0 {
                    (offsets.len(), lanes, pitch)
                } else if self.family.is_cjk() {
                    cjk_batch(rest)
                } else {
                    #[cfg(target_arch = "aarch64")]
                    {
                        coreml::plan_batch(rest, |r| (r.window.width + 64).min(1024))
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        (
                            1,
                            1,
                            (rest[0].window.width + 64)
                                .clamp(128, 1024)
                                .next_power_of_two(),
                        )
                    }
                };
                let (next, tail) = rest.split_at(used);
                rest = tail;
                if lanes == 0 {
                    input.clear();
                    input.resize(count * HEIGHT * width, -1.0);
                    for (r, strip) in next.iter().zip(input.chunks_exact_mut(HEIGHT * width)) {
                        let p = &r.window;
                        for (dst, src) in strip
                            .chunks_exact_mut(width)
                            .zip(p.data.chunks_exact(p.width))
                        {
                            dst[..p.width].copy_from_slice(src);
                        }
                    }
                }
                stats.prepare_us += elapsed(before);
                let before = Instant::now();
                self.predict(&input, count, width, output)?;
                stats.predict_us += elapsed(before);
                stats.batches += 1;
                let before = Instant::now();
                for (index, row) in next.iter().enumerate() {
                    let p = &row.window;
                    let path = (0..p.width / STRIDE).map(|t| {
                        let step = offsets
                            .get(index)
                            .copied()
                            .unwrap_or(index * (width / STRIDE))
                            + t;
                        if !output.tokens.is_empty() {
                            let token = output.tokens[step];
                            return (token.index != 0)
                                .then_some((token.index as usize, token.confidence));
                        }
                        let offset = step * classes;
                        let range = offset..offset + classes;
                        if output.half.is_empty() {
                            decode::winner(&output.logits[range])
                        } else {
                            coreml::half_token(&output.half[range], output.peaks[step])
                        }
                    });
                    if let Some(i) = row.group {
                        groups[i].1.push((p, path.collect::<Vec<_>>()));
                    } else {
                        keep(decode::script_path(path, p, alphabet, refine_cjk), row.rect);
                    }
                }
                stats.decode_us += elapsed(before);
            }
            let before = Instant::now();
            for (rect, parts) in groups {
                let line = preprocess::rejoin_with(parts, 1, |path, prep| {
                    decode::script_path(path.iter().copied(), prep, alphabet, refine_cjk)
                });
                keep(line, rect);
            }
            stats.decode_us += elapsed(before);
        }
        if self.family == Family::Rtl {
            let before = Instant::now();
            for line in &mut lines {
                logical_order(line)?;
            }
            stats.decode_us += elapsed(before);
        }
        incremental::sort_lines(&mut lines);
        stats.rejected = regions.len() - lines.len();
        stats.total_us = elapsed(start);
        Ok((lines, stats))
    }
}

// The RTL network emits visual left-to-right labels. ICU's inverse bidi mode
// recovers the logical line, including mirrored punctuation, numbers, Latin
// runs and marks. Character positions keep each word on its original pixels.
fn logical_order(line: &mut Line) -> Result<(), String> {
    if !line
        .text
        .chars()
        .any(|c| matches!(c as u32, 0x0590..=0x06ff) && c.is_alphabetic())
    {
        return Ok(());
    }
    let source = line.text.encode_utf16().collect::<Vec<_>>();
    let n = i32::try_from(source.len()).map_err(|_| "Oversized RTL line")?;
    let mut logical = vec![0u16; source.len()];
    let mut order = vec![0i32; source.len()];
    // SAFETY: All three slices have n initialized entries, with independent
    // storage. ICU has no options enabled that can lengthen the output map.
    if !unsafe {
        sokol_world_read_order(source.as_ptr(), n, logical.as_mut_ptr(), order.as_mut_ptr())
    } {
        return Err("Cannot restore RTL reading order".into());
    }
    let text = String::from_utf16(&logical).map_err(|_| "Invalid RTL character")?;
    let mut word = 0;
    let mut index = Vec::with_capacity(source.len());
    for (i, &ch) in source.iter().enumerate() {
        if i > 0 && source[i - 1] == 32 && ch != 32 {
            word += 1;
        }
        index.push(word);
    }
    let mut words = Vec::with_capacity(line.words.len());
    let mut start = true;
    for (ch, source_position) in text.chars().zip(order) {
        if ch == ' ' {
            start = true;
            continue;
        }
        let original = index
            .get(source_position as usize)
            .and_then(|&id| line.words.get(id))
            .ok_or("Invalid RTL word map")?;
        if start {
            words.push(crate::Word {
                text: String::new(),
                rect: original.rect,
                confidence: original.confidence,
            });
            start = false;
        }
        let current = words.last_mut().unwrap();
        current.text.push(ch);
        let x = current.rect.x.min(original.rect.x);
        let right = current.rect.right().max(original.rect.right());
        current.rect.x = x;
        current.rect.width = right - x;
        current.confidence = current.confidence.min(original.confidence);
    }
    line.text = text;
    line.words = words;
    Ok(())
}
