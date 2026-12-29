//! Optional, explicit Sokol and PP-OCR recognizers for horizontal screen text on macOS.
//!
//! Use the V4 screen packages in `models/v4/SokolPacks`. [Reader] runs entirely
//! on the caller's Mac, never downloads models, and never invokes Vision. Load
//! once on a worker thread. Initial Core ML compilation can take several seconds.
use crate::{
    Compute, Frame, Line, Options, Profile, Rect, Word, coreml, detect, engine::MAX_LINES,
    incremental, preprocess,
};
use std::{
    ffi::{CStr, CString, c_void},
    os::unix::ffi::OsStrExt,
    path::Path,
    ptr::NonNull,
    sync::Mutex,
    time::Instant,
};

#[path = "east_asia.rs"]
mod east_asia;
#[path = "script_context.rs"]
mod script_context;

const H: usize = 48;
const STRIDE: usize = 8;
// Both supported Core ML batch sizes share the same width and CTC stride.
// Align overlaps so adjoining windows share their CTC time coordinates.
const MAX_BATCH: usize = 4;
const WIDTH: usize = 640;
const OVERLAP: usize = 160;
const PAD: usize = 7;

unsafe extern "C" {
    fn sokol_world_open(
        path: *const u8,
        name: *const u8,
        compute: i32,
        symbols: *mut u8,
        capacity: usize,
        error: *mut u8,
        error_size: usize,
    ) -> *mut c_void;
    fn sokol_world_batch(model: *mut c_void) -> i32;
    fn sokol_world_close(model: *mut c_void);
    fn sokol_world_predict(
        model: *mut c_void,
        data: *const f32,
        count: usize,
        width: usize,
        ids: *mut i32,
        scores: *mut f32,
        error: *mut u8,
        error_size: usize,
    ) -> bool;
}

fn text(bytes: &[u8]) -> String {
    CStr::from_bytes_until_nul(bytes)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

struct Model(NonNull<c_void>);

// SAFETY: MLModel has no thread affinity. Reader serializes each prediction.
unsafe impl Send for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: open transferred one retained model to us.
        unsafe { sokol_world_close(self.0.as_ptr()) }
    }
}

/// One loaded external recognizer, with its own immutable decoder alphabet.
pub struct Reader {
    backend: Backend,
    name: &'static str,
    language: &'static str,
}
enum Backend {
    Paddle(Paddle),
    Sokol(Box<crate::indic::Reader>),
}
struct Paddle {
    model: Mutex<Model>,
    batch_size: usize,
    symbols: Vec<char>,
    device: Compute,
}

impl Reader {
    pub(crate) fn prepare_stream(&self) -> Result<(), String> {
        match &self.backend {
            Backend::Paddle(_) => Err("Preparing a stream requires native readers".into()),
            Backend::Sokol(reader) => reader.prepare_stream(),
        }
    }

    pub(crate) fn prepare(&self) -> Result<(), String> {
        match &self.backend {
            Backend::Paddle(_) => Ok(()),
            Backend::Sokol(reader) => reader.prepare(),
        }
    }

    /// Select a local package by ISO language code. If supplied, sokol-cjk
    /// serves Chinese, Japanese and Korean together.
    pub fn open(directory: &Path, language: &str) -> Result<Self, String> {
        Self::open_with_device(directory, language, Compute::CoreMl)
    }

    /// Explicit device policy. Non-Core ML runtimes are unavailable for these packs.
    pub fn open_with_device(
        directory: &Path,
        language: &str,
        device: Compute,
    ) -> Result<Self, String> {
        let (language, name, classes) = match language {
            "latin" => ("latin", "PP-OCRv6_small_rec", 18710),
            "latin-mobile" => ("latin-mobile", "latin_PP-OCRv5_mobile_rec", 838),
            "zh" => ("zh", "PP-OCRv6_small_rec", 18710),
            "ja" => ("ja", "PP-OCRv6_small_rec", 18710),
            "ko" => ("ko", "korean_PP-OCRv5_mobile_rec", 11947),
            "ar" => ("ar", "arabic_PP-OCRv5_mobile_rec", 749),
            "hi" => ("hi", "devanagari_PP-OCRv5_mobile_rec", 570),
            "th" => ("th", "th_PP-OCRv5_mobile_rec", 526),
            "bn" => ("bn", "translator-ppocr-rec-indic", 421),
            "he" => ("he", "translator-ppocr-rec-hebrew", 116),
            _ => return Err(format!("Unsupported language for external OCR: {language}")),
        };
        if let Some(family) = crate::indic::Family::for_language(language)
            && family.installed(directory)?
        {
            return Ok(Self {
                backend: Backend::Sokol(Box::new(crate::indic::Reader::open(
                    directory, device, family,
                )?)),
                name: family.name(),
                language,
            });
        }
        let (device, units) = match device {
            Compute::Auto | Compute::CoreMl => (Compute::CoreMl, coreml::Compute::All),
            Compute::CoreMlCpu => (device, coreml::Compute::Cpu),
            Compute::CoreMlGpu => (device, coreml::Compute::CpuGpu),
            Compute::CoreMlNeural => (device, coreml::Compute::CpuNeuralEngine),
            _ => return Err("External PP-OCR models require Core ML".into()),
        };
        let source = directory.join(format!("{name}.mlpackage"));
        if !source.is_dir() {
            return Err(format!(
                "Missing {language} OCR package: {}",
                source.display()
            ));
        }
        let compiled = coreml::compiled_model(&source)?;
        let path = CString::new(compiled.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        let id = CString::new(name).unwrap();
        let mut bytes = vec![0; classes * 4];
        let mut error = [0; 1024];
        // SAFETY: the C strings and both output buffers remain live for the call.
        let ptr = unsafe {
            sokol_world_open(
                path.as_ptr().cast(),
                id.as_ptr().cast(),
                units as i32,
                bytes.as_mut_ptr(),
                bytes.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let model = Model(NonNull::new(ptr).ok_or_else(|| format!("{name}: {}", text(&error)))?);
        // SAFETY: the retained model is live and not yet shared with callers.
        // The native query also checks the fixed input width.
        let batch_size = unsafe { sokol_world_batch(model.0.as_ptr()) } as usize;
        if !matches!(batch_size, 2 | MAX_BATCH) {
            return Err(format!("Expected two or four 640-pixel strips for {name}"));
        }
        let symbols: Vec<_> = std::iter::once('\0').chain(text(&bytes).chars()).collect();
        if symbols.len() != classes {
            return Err(format!("Incorrect class count for {name}"));
        }
        Ok(Self {
            backend: Backend::Paddle(Paddle {
                model: Mutex::new(model),
                batch_size,
                symbols,
                device,
            }),
            name,
            language,
        })
    }

    pub fn model(&self) -> &'static str {
        self.name
    }
    pub fn language(&self) -> &'static str {
        self.language
    }

    pub fn recognize(&self, frame: Frame<'_>, options: Options) -> Result<Vec<Line>, String> {
        self.profile(frame, options).map(|p| p.0)
    }

    /// Detect with Sokol, then read all boxes with this package.
    pub fn profile(
        &self,
        frame: Frame<'_>,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        let rects = if options.line {
            vec![frame.bounds()]
        } else {
            detect(frame)?
        };
        let detect_us = if options.line { 0 } else { micros(start) };
        let (lines, mut stats) = self.regions_profile(frame, &rects, options)?;
        stats.detect_us = detect_us;
        stats.total_us = micros(start);
        Ok((lines, stats))
    }

    /// Read a crop and translate all positions back to the original frame.
    pub fn region_profile(
        &self,
        frame: Frame<'_>,
        rect: Rect,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let crop = frame.crop(rect).ok_or("OCR region is outside the frame")?;
        let (mut lines, profile) = self.profile(crop, options)?;
        for line in &mut lines {
            line.translate(rect.x, rect.y);
        }
        Ok((lines, profile))
    }

    /// Read known horizontal text regions. Accepted lines retain their original
    /// input rectangles. No detector, script routing, spellcheck or translation.
    pub fn regions_profile(
        &self,
        frame: Frame<'_>,
        regions: &[Rect],
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        let paddle = match &self.backend {
            Backend::Sokol(reader) => {
                return reader.regions_profile(frame, regions, options.literal);
            }
            Backend::Paddle(paddle) => paddle,
        };
        frame.validate()?;
        if regions.len() > MAX_LINES
            || regions.iter().any(|r| frame.crop(*r).is_none())
            || regions.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
        {
            return Err("Invalid or excessive external OCR regions".into());
        }
        let mut stats = Profile {
            candidates: regions.len(),
            device: paddle.device,
            ..Profile::default()
        };
        let mut lines = Vec::new();
        let mut batch = vec![0.0; paddle.batch_size * H * WIDTH];
        let mut pending = regions.iter();
        while pending.len() > 0 {
            let before = Instant::now();
            let mut rows = Vec::new();
            let mut windows = Vec::new();
            for &rect in pending.by_ref() {
                if let Some(row) = Row::prepare(frame, rect, self.language)? {
                    let mut offset = 0;
                    loop {
                        windows.push(Window {
                            row: rows.len(),
                            offset,
                            width: (row.width - offset).min(WIDTH),
                        });
                        if offset + WIDTH >= row.width {
                            break;
                        }
                        offset += WIDTH - OVERLAP;
                    }
                    rows.push(row);
                    if windows.len() >= 32 {
                        break;
                    }
                }
            }
            stats.windows += windows.len();
            if stats.windows > 2 * MAX_LINES {
                return Err("Too many external OCR windows. Read a smaller area.".into());
            }
            stats.prepare_us += micros(before);
            for group in windows.chunks(paddle.batch_size) {
                let before = Instant::now();
                batch.fill(0.0);
                for (window, dst) in group.iter().zip(batch.as_chunks_mut::<{ H * WIDTH }>().0) {
                    let row = &rows[window.row];
                    for (src, dst) in row
                        .pixels
                        .chunks_exact(row.width)
                        .zip(dst.as_chunks_mut::<WIDTH>().0)
                    {
                        dst[..window.width]
                            .copy_from_slice(&src[window.offset..window.offset + window.width]);
                    }
                }
                stats.prepare_us += micros(before);
                let before = Instant::now();
                let scores = self.predict(paddle, &batch)?;
                stats.predict_us += micros(before);
                stats.batches += 1;
                let before = Instant::now();
                for (window, result) in group.iter().zip(scores.as_chunks::<{ WIDTH / STRIDE }>().0)
                {
                    let row = &mut rows[window.row];
                    // Consecutive windows differ by an exact number of CTC
                    // steps. Keep the centre of the overlap, then collapse once.
                    let first = if window.offset == 0 {
                        0
                    } else {
                        OVERLAP / 2 / STRIDE
                    };
                    let end = if window.offset + window.width == row.width {
                        window.width.div_ceil(STRIDE)
                    } else {
                        (WIDTH - OVERLAP / 2) / STRIDE
                    };
                    let start = window.offset / STRIDE;
                    row.frames[start + first..start + end].copy_from_slice(&result[first..end]);
                }
                stats.decode_us += micros(before);
            }
            let before = Instant::now();
            lines.extend(
                rows.into_iter()
                    .filter_map(|row| row.decode(self.language, options.literal)),
            );
            stats.decode_us += micros(before);
        }
        incremental::sort_lines(&mut lines);
        stats.rejected = stats.candidates - lines.len();
        stats.total_us = micros(start);
        Ok((lines, stats))
    }

    fn predict(&self, paddle: &Paddle, pixels: &[f32]) -> Result<Vec<(char, f32)>, String> {
        let model = paddle
            .model
            .lock()
            .map_err(|_| "External OCR model lock poisoned")?;
        let mut ids = [0; MAX_BATCH * WIDTH / STRIDE];
        let mut scores = [0.0; MAX_BATCH * WIDTH / STRIDE];
        let mut error = [0; 1024];
        // SAFETY: the batch size is checked against MAX_BATCH at open. Core ML
        // consumes count * 48 * width floats synchronously and returns two
        // arrays of count * width / 8 elements, verified by the native wrapper.
        let ok = unsafe {
            sokol_world_predict(
                model.0.as_ptr(),
                pixels.as_ptr(),
                paddle.batch_size,
                WIDTH,
                ids.as_mut_ptr(),
                scores.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !ok {
            return Err(format!("{}: {}", self.name, text(&error)));
        }
        ids.into_iter()
            .zip(scores)
            .take(paddle.batch_size * WIDTH / STRIDE)
            .map(|(id, score)| {
                let symbol = paddle
                    .symbols
                    .get(id as usize)
                    .ok_or("Invalid external OCR class ID")?;
                if !score.is_finite() || !(0.0..=1.01).contains(&score) {
                    return Err("Invalid external OCR confidence".into());
                }
                Ok((*symbol, score.min(1.0)))
            })
            .collect()
    }
}

fn micros(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

struct Window {
    row: usize,
    offset: usize,
    width: usize,
}

struct Row {
    rect: Rect,
    ink: Rect,
    width: usize,
    pixels: Vec<f32>,
    frames: Vec<(char, f32)>,
}

struct Glyph {
    ch: char,
    step: usize,
    confidence: f32,
}

impl Row {
    fn prepare(frame: Frame<'_>, rect: Rect, language: &str) -> Result<Option<Self>, String> {
        let mask = preprocess::make_mask(frame, rect);
        let peak = preprocess::ink_level(&mask);
        if peak == 0 {
            return Ok(None);
        }
        let stride = rect.width as usize;
        let Some(ink) = preprocess::trim(&mask, stride, (peak / 10).max(4)) else {
            return Ok(None);
        };
        // Give stacked Devanagari vowel marks more vertical resolution.
        // The other readers work best with a five-pixel top and bottom margin.
        let height = if language == "hi" { 44 } else { 38 };
        let content =
            ((ink.width as usize * height + ink.height as usize / 2) / ink.height as usize).max(1);
        let width = content + 2 * PAD;
        if width > 32 * (WIDTH - OVERLAP) {
            return Err("External OCR row is too wide. Read a shorter line.".into());
        }
        let mut pixels = vec![1.0; H * width];
        let xs = preprocess::sample_axis(ink.width as usize, content);
        let ys = preprocess::sample_axis(ink.height as usize, height);
        let gain = 2.0 / peak as f32;
        let data = &mask[ink.y as usize * stride + ink.x as usize..];
        for (y, (a, b, t)) in ys.into_iter().enumerate() {
            let left = (y + (H - height) / 2) * width + PAD;
            let sample = |x| {
                let p = data[a * stride + x] as f32;
                p + (data[b * stride + x] as f32 - p) * t
            };
            for (dst, &(l, r, f)) in pixels[left..left + content].iter_mut().zip(&xs) {
                *dst = 1.0 - (gain * (sample(l) * (1.0 - f) + sample(r) * f)).min(2.0);
            }
        }
        Ok(Some(Self {
            rect,
            ink: ink.translated(rect.x, rect.y),
            width,
            pixels,
            frames: vec![('\0', 0.0); width.div_ceil(STRIDE)],
        }))
    }

    fn decode(self, lang: &str, literal: bool) -> Option<Line> {
        let mut glyphs = Vec::new();
        let mut last = '\0';
        for (step, (ch, confidence)) in self.frames.into_iter().enumerate() {
            if ch != last && ch != '\0' {
                glyphs.push(Glyph {
                    ch,
                    step,
                    confidence,
                });
            }
            last = ch;
        }
        if lang == "ko" && !literal {
            restore_korean_spaces(&mut glyphs, &self.pixels, self.width);
        }
        if matches!(lang, "ar" | "he") {
            logical_order(&mut glyphs);
            if !literal
                && lang == "ar"
                && glyphs.len() > 3
                // A standalone hamza can itself be the small isolated component.
                && glyphs.last().is_some_and(|g| ('آ'..='ي').contains(&g.ch))
                && isolated_period(&self.pixels, self.width)
            {
                glyphs.push(Glyph {
                    ch: '.',
                    step: 0,
                    confidence: glyphs.last()?.confidence,
                });
            }
            if !literal && lang == "he" {
                // In Hebrew words a samekh can be visually identical to a Latin O.
                for word in glyphs.split_mut(|g| g.ch.is_whitespace()) {
                    if word.len() >= 3
                        && word.iter().filter(|g| g.ch == 'O').count() == 1
                        && word
                            .iter()
                            .all(|g| g.ch == 'O' || ('א'..='ת').contains(&g.ch))
                    {
                        for g in word.iter_mut().filter(|g| g.ch == 'O') {
                            g.ch = 'ס'
                        }
                    }
                }
            }
        }
        if !literal {
            east_asia::refine(lang, &mut glyphs, &self.pixels, self.width);
        }
        let mut line = Line {
            rect: self.rect,
            weakest: 1.0,
            ..Line::default()
        };
        let mut sum = 0.0;
        let mut n = 0;
        let project = |x: usize| {
            let frac = (x.saturating_sub(PAD) as f32 / (self.width - 2 * PAD) as f32).min(1.0);
            self.ink.x + (self.ink.width as f32 * frac).round() as u32
        };

        for word in glyphs.split(|g| g.ch.is_whitespace()) {
            if word.is_empty() {
                if literal && !line.text.is_empty() {
                    line.text.push(' ');
                }
                continue;
            }
            let mut start = usize::MAX;
            let mut end = 0;
            let mut text = String::new();
            let mut conf = 0.0;
            for g in word {
                start = start.min(g.step);
                end = end.max(g.step + 1);
                text.push(g.ch);
                conf += g.confidence;
                line.weakest = line.weakest.min(g.confidence);
            }
            sum += conf;
            n += word.len();
            if !line.text.is_empty() {
                line.text.push(' ');
            }

            line.text.push_str(&text);
            let x = project((start * STRIDE).saturating_sub(STRIDE / 2)).min(self.ink.right() - 1);
            let right = project(end * STRIDE + STRIDE / 2).max(x + 1);
            line.words.push(Word {
                text,
                rect: Rect::new(x, self.ink.y, right - x, self.ink.height),
                confidence: conf / word.len() as f32,
            });
        }
        if n == 0 {
            return None;
        }
        line.confidence = sum / n as f32;
        if !literal {
            script_context::refine(lang, &mut line, &self.pixels, self.width);
        }
        (line.confidence >= 0.5).then_some(line)
    }
}

// Both RTL families emit glyphs in visual order. Reverse the line, preserving
// Latin and numeric spans in their original order, including decimal points.
fn logical_order(glyphs: &mut [Glyph]) {
    let rtl = |g: &Glyph| {
        matches!(g.ch as u32, 0x590..=0x65f | 0x66e..=0x6ef | 0x6fa..=0x8ff
        | 0xfb1d..=0xfdff | 0xfe70..=0xfefc)
    };
    let Some(first) = glyphs.iter().position(rtl) else {
        return;
    };
    let last = glyphs.iter().rposition(rtl).unwrap();
    // In a Latin sentence or source line, preserve both the prefix and
    // suffix around the embedded RTL run.
    let latin = |g: &Glyph| g.ch.is_ascii_alphabetic();
    let glyphs = if glyphs[..first].iter().any(latin)
        && (glyphs[last + 1..].iter().any(latin) || glyphs[..first].iter().any(|g| g.ch == '='))
    {
        &mut glyphs[first..=last]
    } else {
        glyphs
    };
    glyphs.reverse();
    for span in glyphs.split_mut(rtl) {
        let strong = |g: &Glyph| g.ch.is_alphanumeric();
        if let (Some(a), Some(b)) = (span.iter().position(strong), span.iter().rposition(strong)) {
            span[a..=b].reverse();
        }
    }
}

// A global pitch misplaces breaks after several spaces and can split wide
// side bearings in serif Hangul. Look for an empty strip between adjacent
// CTC peaks instead. Existing spaces give a local example of a word gap.
fn restore_korean_spaces(glyphs: &mut Vec<Glyph>, pixels: &[f32], width: usize) {
    let body = match glyphs.split_last() {
        Some((last, rest)) if matches!(last.ch, '.' | '?' | '!') => rest,
        _ => glyphs.as_slice(),
    };
    if !body
        .iter()
        .all(|g| g.ch == ' ' || ('가'..='힣').contains(&g.ch))
    {
        return;
    }
    let count = body.iter().filter(|g| g.ch != ' ').count();
    let pitch = (width - 2 * PAD) as f32 / count.max(1) as f32;
    if count < 2 || !(26.0..=54.0).contains(&pitch) {
        return;
    }
    let mut gaps = vec![0; glyphs.len()];
    let mut known = 0;
    let mut previous = None;
    for (i, glyph) in body.iter().enumerate().filter(|(_, g)| g.ch != ' ') {
        let right = glyph.step * STRIDE + STRIDE / 2;
        let Some((j, left)) = previous.replace((i, right)) else {
            continue;
        };
        let mut blank = 0;
        for x in left..right.min(width - PAD) {
            if (0..H).all(|y| pixels[y * width + x] > 0.64) {
                blank += 1;
                continue;
            }
            // Compare doubled centers to allow one frame of alignment jitter.
            if (2 * x - blank).abs_diff(left + right) <= 2 * STRIDE {
                gaps[i] = gaps[i].max(blank);
            }
            blank = 0;
        }
        if j + 1 < i {
            known = known.max(gaps[i]);
        }
    }

    let mut out: Vec<Glyph> = Vec::with_capacity(glyphs.len());
    for (glyph, gap) in glyphs.drain(..).zip(gaps) {
        if gap >= 10
            && 4.0 * gap as f32 >= pitch
            && 5 * gap >= 3 * known
            && let Some(prev) = out.last()
            && prev.ch != ' '
        {
            out.push(Glyph {
                ch: ' ',
                step: (prev.step + glyph.step) / 2,
                confidence: 1.0,
            });
        }
        out.push(glyph);
    }
    *glyphs = out;
}

// The Arabic reader can miss small stops on antialiased 1x screens.
// Inspect the physical left edge at half its own peak contrast so a one-pixel
// mark can survive resampling. Require a compact component near the baseline
// and several pixels of clear space before the last Arabic letter.
fn isolated_period(pixels: &[f32], width: usize) -> bool {
    let contrast = |x: usize, y: usize| 1.0 - pixels[y * width + x];
    let peak = (PAD..PAD + 5)
        .flat_map(|x| (0..H).map(move |y| contrast(x, y)))
        .fold(0.0, f32::max);
    if peak < 0.4 {
        return false;
    }
    let ink = |x, y| contrast(x, y) > peak * 0.5;
    let occupied = |x| (0..H).any(|y| ink(x, y));
    let Some(left) = (PAD..PAD + 5).find(|&x| occupied(x)) else {
        return false;
    };
    let right = (left..width).find(|&x| !occupied(x)).unwrap_or(width);
    if right - left > 8 || right + 2 >= width || occupied(right + 1) || occupied(right + 2) {
        return false;
    }
    let row = |y: &usize| (left..right).any(|x| ink(x, *y));
    let top = (0..H).find(row).unwrap();
    let bottom = (0..H).rfind(row).unwrap();
    let h = bottom + 1 - top;
    let w = right - left;
    (2..=8).contains(&h) && w * 2 >= h && h * 2 >= w && (23..=39).contains(&bottom)
}
