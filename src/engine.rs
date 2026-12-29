use crate::{
    ALPHABET, Compute, Frame, Line, Options, Rect,
    backend::Backend,
    decode, incremental, layout, orientation,
    preprocess::{self, Prepared},
};
use serde::Serialize;
#[cfg(target_os = "macos")]
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use std::{path::Path, time::Instant};

pub(crate) const MAX_LINES: usize = 4096;

#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct Profile {
    /// Device used for the last batch of this request.
    pub device: Compute,
    pub detect_us: u64,
    pub prepare_us: u64,
    pub predict_us: u64,
    pub decode_us: u64,
    /// Extra time in the visual script classifier (optional language packs).
    pub route_us: u64,
    /// External model loading, preprocessing, prediction and decoding.
    pub expert_us: u64,
    /// Number of routed regions per reader: Sokol, Han/Kana, Hangul, Arabic,
    /// Devanagari, Bengali, Thai, Hebrew. Empty crops do not enter a reader.
    pub expert_regions: [usize; 8],
    /// End-to-end optional orientation pass. Includes its inference and
    /// routing work, also counted under each corresponding stage above.
    pub angle_us: u64,
    pub total_us: u64,
    pub candidates: usize,
    pub batches: usize,
    pub windows: usize,
    pub rejected: usize,
}

/// Find text in a decoded RGBA image without initializing an inference runtime.
pub fn detect(frame: Frame<'_>) -> Result<Vec<Rect>, String> {
    frame.validate()?;
    let rects = layout::detect(frame)?;
    // Bound a single invocation on very noisy inputs. Never truncate a page
    // and return it as if it were complete.
    if rects.len() > MAX_LINES
        || rects.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
    {
        return Err("Too many overlapping text regions. Read a smaller area.".into());
    }
    Ok(rects)
}

/// A loaded model can safely be shared across worker threads. The engine
/// keeps no caller frame or text cache. Compute backends can reuse scratch
/// buffers, which are not guaranteed to be zeroed after inference.
pub struct Engine {
    angles: bool,
    tilt: bool,
    primary: Backend,
    #[cfg(target_os = "macos")]
    adaptive: Option<Adaptive>,
    #[cfg(target_os = "macos")]
    pub(crate) packs: Option<crate::multilingual::Packs>,
}

#[cfg(target_os = "macos")]
#[derive(Default)]
struct Adaptive {
    used: AtomicBool,
    started: OnceLock<()>,
    accelerated: Arc<OnceLock<Backend>>,
    failed: AtomicBool,
}

impl Engine {
    /// Automatic engines start on the bundled CPU graph. Repeated reads
    /// warm up the selected accelerator concurrently. Explicit choices
    /// never silently switch backend or model.
    pub fn embedded(compute: Compute) -> Result<Self, String> {
        let requested = match compute {
            Compute::Auto => match std::env::var("SOKOL_DEVICE") {
                Ok(s) if !s.is_empty() => s.parse()?,
                _ => compute,
            },
            _ => compute,
        };
        let adaptive = requested == Compute::Auto;
        Ok(Self {
            angles: false,
            tilt: false,
            primary: Backend::open(if adaptive { Compute::Cpu } else { requested }, None)?,
            #[cfg(target_os = "macos")]
            adaptive: adaptive.then(Adaptive::default),
            #[cfg(target_os = "macos")]
            packs: None,
        })
    }

    /// Use the caller's model instead of the bundled one. A custom model is
    /// never silently replaced by different weights.
    pub fn load(path: &Path, compute: Compute) -> Result<Self, String> {
        Ok(Self {
            angles: false,
            tilt: false,
            primary: Backend::open(compute, Some(path))?,
            #[cfg(target_os = "macos")]
            adaptive: None,
            #[cfg(target_os = "macos")]
            packs: None,
        })
    }

    /// Also search for tilted, vertical and stepped labels on full images.
    /// This optional pass has additional detection and inference cost.
    /// Single-line reads and caller-supplied boxes remain literal geometries.
    pub fn with_angles(mut self) -> Self {
        self.angles = true;
        self
    }

    /// Recover shallow angled lines whose words have been split.
    /// Implies orientation search. Literal reads use only standard proposals.
    pub fn with_tilt(mut self) -> Self {
        self.angles = true;
        self.tilt = true;
        self
    }

    /// Enable script routing to local Core ML readers in a caller-supplied
    /// directory. A missing requested reader is an error. No download occurs.
    #[cfg(target_os = "macos")]
    pub fn with_language_packs(mut self, directory: &Path) -> Result<Self, String> {
        let policy = if self.adaptive.is_some() {
            Compute::Auto
        } else {
            self.primary.compute()
        };
        self.packs = Some(crate::multilingual::Packs::open(directory, policy)?);
        Ok(self)
    }

    /// Ask Core ML to specialize installed script readers one at a time,
    /// without retaining them. Run on a worker thread. Returning false from
    /// `enabled` stops before the next reader. No caller pixels are needed.
    #[cfg(target_os = "macos")]
    pub fn prepare_language_packs(&self, enabled: impl Fn() -> bool) -> Result<(), String> {
        if let Some(packs) = &self.packs {
            packs.prepare(enabled)?;
        }
        Ok(())
    }

    /// Synchronously load and run the packed Core ML reader on blank data.
    /// With language packs enabled, all three native readers are required
    /// and retained. This trades startup time and memory for fewer stalls
    /// on the first frame in each script. Call on a worker before streaming.
    /// For Auto, use [`Self::warm_up`] instead.
    #[cfg(target_os = "macos")]
    pub fn prepare_stream(&self) -> Result<(), String> {
        let Backend::CoreMl(net, _) = &self.primary else {
            return Err("Preparing a stream requires explicit Core ML".into());
        };
        if net.lanes == 0 {
            return Err("Preparing a stream requires a packed model".into());
        }
        let mut logits = Vec::new();
        let height = crate::coreml::HEIGHT;
        if net.widths == 0 {
            // Fixed graphs pad ordinary strips into a single packed shape.
            net.predict(&vec![-1.; height * 256], 1, 256, &mut logits)?;
            check_logits(&logits)?;
        } else {
            // Each declared width has its own Core ML specialization and
            // a single mask row after the normalized pixels.
            let mut widths = net.widths;
            while widths != 0 {
                let width = 64 * widths.trailing_zeros() as usize;
                let mut image = vec![-1.; (height + 1) * width];
                image[height * width..].fill(1.);
                net.predict(&image, 1, width, &mut logits)?;
                check_logits(&logits)?;
                widths &= widths - 1;
            }
        }
        if let Some(packs) = &self.packs {
            packs.prepare_stream()?;
        }
        Ok(())
    }

    /// Let a long-lived application prepare Auto in advance. Does not
    /// block on device selection or submit caller pixels to the worker.
    pub fn warm_up(&self) {
        #[cfg(target_os = "macos")]
        if let Some(auto) = &self.adaptive {
            auto.started.get_or_init(|| {
                let ready = Arc::downgrade(&auto.accelerated);
                let _ = std::thread::Builder::new()
                    .name("sokol-device".into())
                    .spawn(move || {
                        if ready.strong_count() > 0
                            && let Some(runtime) = crate::calibration::prepare()
                            && let Some(slot) = ready.upgrade()
                        {
                            let _ = slot.set(runtime);
                        }
                    });
            });
        }
    }

    fn active(&self) -> &Backend {
        #[cfg(target_os = "macos")]
        if let Some(auto) = &self.adaptive
            && !auto.failed.load(Ordering::Acquire)
            && let Some(runtime) = auto.accelerated.get()
        {
            return runtime;
        }
        &self.primary
    }

    /// Device ready to service the next request.
    pub fn backend(&self) -> &'static str {
        self.active().compute().name()
    }

    pub fn recognize(&self, frame: Frame<'_>, options: Options) -> Result<Vec<Line>, String> {
        self.profile(frame, options).map(|p| p.0)
    }

    /// Read a crop but report coordinates relative to the original frame.
    pub fn region(
        &self,
        frame: Frame<'_>,
        rect: Rect,
        options: Options,
    ) -> Result<Vec<Line>, String> {
        self.region_profile(frame, rect, options).map(|p| p.0)
    }

    /// Like [Engine::region], including the last device that actually ran
    /// a batch. Automatic device preparation can complete during a read.
    pub fn region_profile(
        &self,
        frame: Frame<'_>,
        rect: Rect,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let view = frame.crop(rect).ok_or("OCR region is outside the frame")?;
        let (mut lines, profile) = self.profile(view, options)?;
        for line in &mut lines {
            line.translate(rect.x, rect.y)
        }
        Ok((lines, profile))
    }

    pub fn profile(
        &self,
        frame: Frame<'_>,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.profile_with_angles(frame, options, self.angles)
    }

    /// Select orientation search for this request only. An application can
    /// share one model between independent screenshots and incremental crops.
    pub fn profile_with_angles(
        &self,
        frame: Frame<'_>,
        options: Options,
        angles: bool,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.profile_with_layout(frame, options, angles, detect)
    }

    pub(crate) fn page_profile(
        &self,
        frame: Frame<'_>,
        options: Options,
        locate: impl Fn(Frame<'_>) -> Result<Vec<Rect>, String>,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.profile_with_layout(frame, options, self.angles, locate)
    }

    fn profile_with_layout(
        &self,
        frame: Frame<'_>,
        options: Options,
        angles: bool,
        detect: impl Fn(Frame<'_>) -> Result<Vec<Rect>, String>,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        let mut rects = if options.line {
            frame.validate()?;
            vec![frame.bounds()]
        } else {
            detect(frame)?
        };
        // Layer separation is appropriate for a single graphic containing
        // a few fragments. Larger layouts can have legitimate colored text
        // next to underlines, and benefit from their original pixels.
        let restored = if angles && !options.line && rects.len() <= 4 {
            orientation::remove_strokes(frame)
        } else {
            None
        };
        let frame = if let Some(data) = restored.as_deref() {
            let view = Frame::new(data, frame.width, frame.height, frame.width as usize * 4)?;
            rects = detect(view)?;
            view
        } else {
            frame
        };
        let detection = if options.line { 0 } else { micros(start) };
        let angles = angles && !options.line;
        let (lines, mut profile) = if angles
            && frame.width >= 6
            && frame.height >= 6
            && frame.bounds().area() >= 512 * 1024
        {
            std::thread::scope(|scope| {
                let helper = std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        orientation::prepare(frame, self.tilt && !options.literal)
                    })
                    .ok();
                self.read_regions(frame, &rects, options, angles, None, helper)
            })
        } else {
            self.read_regions(frame, &rects, options, angles, None, None)
        }?;
        profile.detect_us = detection;
        profile.total_us = micros(start);
        Ok((lines, profile))
    }

    /// Read known boxes, retaining coordinates in the original image. Does
    /// not run the built-in detector or retain a reference to caller pixels.
    pub fn regions_profile(
        &self,
        frame: Frame<'_>,
        regions: &[Rect],
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        frame.validate()?;
        if regions.len() > MAX_LINES
            || regions.iter().any(|r| frame.crop(*r).is_none())
            || regions.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
        {
            return Err("Invalid or excessive recognition regions".into());
        }
        let start = Instant::now();
        let (lines, mut profile) = self.read_regions(frame, regions, options, false, None, None)?;
        profile.total_us = micros(start);
        Ok((lines, profile))
    }

    #[cfg(feature = "cli")]
    pub(crate) fn compact_region(
        &self,
        frame: Frame<'_>,
        region: Rect,
        options: Options,
        scratch: &mut [f32],
    ) -> Result<(Vec<Line>, Profile), String> {
        if self.angles
            || options.line
            || !matches!(&self.primary, Backend::Cpu(_))
            || frame.crop(region).is_none()
        {
            return Err("Compact OCR requires a valid page region and a fixed CPU reader".into());
        }
        #[cfg(target_os = "macos")]
        if self.packs.is_some() || self.adaptive.is_some() {
            return Err("Compact OCR requires a fixed CPU reader without language packs".into());
        }
        self.read_regions(frame, &[region], options, false, Some(scratch), None)
    }

    fn read_regions(
        &self,
        frame: Frame<'_>,
        regions: &[Rect],
        options: Options,
        angles: bool,
        scratch: Option<&mut [f32]>,
        helper: Option<std::thread::ScopedJoinHandle<'_, orientation::SearchMask>>,
    ) -> Result<(Vec<Line>, Profile), String> {
        #[cfg(target_os = "macos")]
        if let Some(auto) = &self.adaptive
            && auto.used.swap(true, Ordering::Relaxed)
        {
            self.warm_up();
        }
        // Pin the backend until this read is over, including follow-up crops.
        let device = self.active();
        let mut pass = Pass {
            engine: self,
            device,
            stats: Profile {
                device: device.compute(),
                candidates: regions.len(),
                ..Default::default()
            },
            batch: Vec::new(),
            logits: Vec::new(),
            scratch,
        };
        let mut lines = Vec::with_capacity(regions.len());
        #[cfg(target_os = "macos")]
        let mut classifier = crate::script_router::Classifier::default();
        let mut pending = regions.iter();
        while !pending.as_slice().is_empty() {
            let before = Instant::now();
            let mut chunks = Vec::new();
            let mut count = 0;
            for &rect in pending.by_ref() {
                let windows = preprocess::prepare_parts(frame, rect, options.line);
                if windows.is_empty() {
                    continue;
                }
                count += windows.len();
                chunks.push((rect, windows));
                if count >= 64 {
                    break;
                }
            }
            pass.stats.prepare_us += micros(before);
            #[cfg(target_os = "macos")]
            let start = lines.len();
            #[cfg(target_os = "macos")]
            let mut joins = Vec::new();
            #[cfg(target_os = "macos")]
            let mut quotes = Vec::new();
            #[cfg(target_os = "macos")]
            let mut uncertain = Vec::new();
            #[cfg(target_os = "macos")]
            let mut external: [Vec<Rect>; 8] = std::array::from_fn(|_| Vec::new());
            #[cfg(target_os = "macos")]
            if self.packs.is_some() {
                let before = Instant::now();
                let strips: Vec<_> = chunks
                    .iter()
                    .map(|(_, windows)| &windows[windows.len() / 2])
                    .collect();
                let mut readers: Vec<_> = classifier
                    .primary_margin(&strips)
                    .into_iter()
                    .zip(&chunks)
                    .map(|((reader, margin), (rect, parts))| {
                        if !options.literal && !options.line && reader != 0 && parts.len() == 1 {
                            if standalone_dash(&parts[0]) {
                                return 0;
                            }
                            if margin <= 8. {
                                uncertain.push(*rect);
                            }
                        }
                        reader
                    })
                    .collect();
                if !options.literal {
                    joins = crate::inline::split(
                        frame,
                        regions,
                        &mut chunks,
                        &mut readers,
                        &mut classifier,
                    );
                }
                if !options.literal {
                    quotes = crate::quoted::plan(
                        frame,
                        &chunks,
                        &mut readers,
                        &mut classifier,
                        &mut external,
                    );
                    for quote in &quotes {
                        pass.stats.expert_regions[quote.reader()] += 1;
                    }
                }
                let mut readers = readers.into_iter();
                chunks.retain(|(rect, _)| {
                    let i = readers.next().unwrap();
                    pass.stats.expert_regions[i] += 1;
                    if i != 0 {
                        external[i].push(*rect);
                    }
                    i == 0
                });
                pass.stats.route_us += micros(before);
            } else {
                pass.stats.expert_regions[0] += chunks.len();
            }
            #[cfg(not(target_os = "macos"))]
            {
                pass.stats.expert_regions[0] += chunks.len();
            }
            let mut rows = Vec::with_capacity(count);
            let mut groups = 0;
            for (_, windows) in chunks {
                let group = (windows.len() > 1).then(|| {
                    groups += 1;
                    groups - 1
                });
                rows.extend(windows.into_iter().map(|pixels| Row { pixels, group }));
            }
            #[cfg(target_os = "macos")]
            if let Some(packs) = &self.packs
                && external.iter().any(|v| !v.is_empty())
            {
                pass.with_experts(&mut rows, groups, options.literal, &mut lines, |stats| {
                    let mut extra = Vec::new();
                    packs.recognize(frame, &external, options, stats, &mut extra)?;
                    Ok(extra)
                })?;
            } else {
                pass.infer(&mut rows, groups, options.literal, &mut lines)?;
            }
            #[cfg(not(target_os = "macos"))]
            pass.infer(&mut rows, groups, options.literal, &mut lines)?;
            #[cfg(target_os = "macos")]
            crate::quoted::rejoin(&mut lines, start, quotes);
            #[cfg(target_os = "macos")]
            crate::inline::rejoin(&mut lines, start, &joins);
            #[cfg(target_os = "macos")]
            if !options.line && (!uncertain.is_empty() || !joins.is_empty()) {
                pass.reconsider(frame, &uncertain, &joins, &mut lines[start..])?;
            }
        }
        if angles {
            let start = Instant::now();
            let prepared = helper
                .map(|h| h.join().map_err(|_| "Orientation mask worker panicked"))
                .transpose()?;
            let tilt = self.tilt && !options.literal;
            orientation::refine(frame, &mut lines, prepared, tilt, |strips| {
                pass.stats.candidates += strips.len();
                #[cfg(target_os = "macos")]
                let strips = {
                    let mut strips = strips;
                    if strips.len() > 1 {
                        let prepared: Vec<_> = strips.iter().map(|strip| &strip.pixels).collect();
                        let probabilities = classifier.upright(&prepared);
                        orientation::retain_headings(&mut strips, &probabilities);
                    }
                    strips
                };
                let mut found = Vec::new();
                let mut rows = Vec::with_capacity(strips.len());
                #[cfg(target_os = "macos")]
                if let Some(packs) = &self.packs {
                    let before = Instant::now();
                    let prepared: Vec<_> = strips.iter().map(|strip| &strip.pixels).collect();
                    let readers = classifier.classify(&prepared);
                    let mut external: [Vec<orientation::Strip>; 8] =
                        std::array::from_fn(|_| Vec::new());
                    for (strip, i) in strips.into_iter().zip(readers) {
                        pass.stats.expert_regions[i] += 1;
                        if i == 0 {
                            rows.push(Row {
                                pixels: strip.pixels,
                                group: None,
                            });
                        } else {
                            external[i].push(strip);
                        }
                    }
                    pass.stats.route_us += micros(before);
                    if external.iter().any(|v| !v.is_empty()) {
                        pass.with_experts(&mut rows, 0, options.literal, &mut found, |stats| {
                            orientation::recognize_masks(&external, |atlas, regions| {
                                let mut extra = Vec::new();
                                packs.recognize(atlas, regions, options, stats, &mut extra)?;
                                Ok(extra)
                            })
                        })?;
                        return Ok(found);
                    }
                } else {
                    append_strips(strips, &mut rows, &mut pass.stats);
                }
                #[cfg(not(target_os = "macos"))]
                append_strips(strips, &mut rows, &mut pass.stats);
                pass.infer(&mut rows, 0, options.literal, &mut found)?;
                Ok(found)
            })?;
            pass.stats.angle_us = micros(start);
        }
        if !options.line && !options.literal {
            layout::resolve_cells(&mut lines);
            // Donors outside a changed crop cannot participate in a local
            // update. Limit cross-line corrections to whole-frame reads.
            if angles {
                crate::adaptation::refine(frame, &mut lines);
            }
            decode::tighten(&mut lines);
        }
        incremental::sort_lines(&mut lines);
        pass.stats.rejected = pass.stats.candidates.saturating_sub(lines.len());
        Ok((lines, pass.stats))
    }

    fn predict<'a>(
        &'a self,
        active: &'a Backend,
        input: &[f32],
        count: usize,
        width: usize,
        out: &mut Vec<f32>,
        mut scratch: Option<&mut [f32]>,
    ) -> Result<Option<&'a Backend>, String> {
        let mut run = |backend: &Backend, logits: &mut Vec<f32>| {
            match (backend, scratch.as_deref_mut()) {
                (Backend::Cpu(cpu), Some(page)) => {
                    cpu.predict_with_scratch(input, count, width, logits, Some(page))?
                }
                _ => backend.predict(input, count, width, logits)?,
            }
            check_logits(logits)
        };
        match run(active, out) {
            #[cfg(target_os = "macos")]
            Err(_) if self.adaptive.is_some() && active.compute() != Compute::Cpu => {
                if let Some(auto) = &self.adaptive {
                    auto.failed.store(true, Ordering::Release);
                }
                if active.lanes() != 0 {
                    return Ok(None);
                }
                run(&self.primary, out)?;
                Ok(Some(&self.primary))
            }
            result => result.map(|_| Some(active)),
        }
    }
}

// A detached dash stretched to cap height has no useful script
// evidence. Send one solid horizontal stroke to the embedded reader,
// which supports all the dash variants handled by resolve_cells.
#[cfg(target_os = "macos")]
fn standalone_dash(row: &Prepared) -> bool {
    let b = row.content;
    if b.height > 7 || !(5..=64).contains(&b.width) || b.width < 4 * b.height || row.ink_width < 3 {
        return false;
    }
    // A headline on an Indic word also spans the strip, but is thin
    // relative to the letters below it. A two-pixel dash may resample
    // darker on one side, so count solid rows across the whole strip.
    let height = row.data.len() / row.width;
    let solid = row
        .data
        .chunks_exact(row.width)
        .filter(|p| {
            p[row.left + 1..row.left + row.ink_width - 1]
                .iter()
                .all(|&x| x > -0.5)
        })
        .count();
    solid * 8 >= height
}

fn check_logits(logits: &[f32]) -> Result<(), String> {
    // Removing the sign bit orders both infinities and all NaNs
    // above finite magnitudes. LLVM can vectorize this integer maximum.
    let peak = logits
        .iter()
        .fold(0_u32, |max, v| max.max(v.to_bits() & 0x7fff_ffff));
    if peak >= f32::INFINITY.to_bits() {
        return Err("Non-finite OCR output".into());
    }
    Ok(())
}

fn micros(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

struct Pass<'a> {
    engine: &'a Engine,
    device: &'a Backend,
    stats: Profile,
    batch: Vec<f32>,
    logits: Vec<f32>,
    scratch: Option<&'a mut [f32]>,
}

impl Pass<'_> {
    // A weak script vote on a narrow label can obscure a much stronger
    // transcription. A script transition around punctuation may also
    // separate two numeric fields which should be read together.
    #[cfg(target_os = "macos")]
    fn reconsider(
        &mut self,
        frame: Frame<'_>,
        uncertain: &[Rect],
        joins: &[crate::inline::Join],
        lines: &mut [Line],
    ) -> Result<(), String> {
        let start = Instant::now();
        let limit = 8.min((2 * MAX_LINES).saturating_sub(self.stats.windows));
        let mut rows: Vec<_> = lines
            .iter()
            .filter(|l| {
                l.weakest < 0.98 && uncertain.contains(&l.rect)
                    || crate::inline::numeric_candidate(l, joins)
            })
            .filter_map(|line| {
                let mut parts = preprocess::prepare_parts(frame, line.rect, false);
                if parts.len() != 1 {
                    return None;
                }
                let pixels = parts.pop()?;
                (pixels.content == line.rect).then_some(Row {
                    pixels,
                    group: None,
                })
            })
            .take(limit)
            .collect();
        self.stats.prepare_us += micros(start);
        if rows.is_empty() {
            return Ok(());
        }
        self.stats.expert_regions[0] += rows.len();
        let mut alternatives = Vec::new();
        self.infer(&mut rows, 0, false, &mut alternatives)?;
        for primary in alternatives {
            let Some(chosen) = lines.iter_mut().find(|line| line.rect == primary.rect) else {
                continue;
            };
            if primary.confidence <= 0.99 || primary.weakest < 0.90 {
                continue;
            }
            // Dropping a word can spuriously increase confidence. Do not
            // replace a script reader with a substring of its own result.
            let stronger = uncertain.contains(&primary.rect)
                && 5. * (1. - primary.confidence) < 1. - chosen.confidence
                && primary
                    .text
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .nth(1)
                    .is_some()
                && !chosen.text.contains(primary.text.as_str());
            if stronger
                || crate::inline::numeric_candidate(chosen, joins)
                    && crate::inline::numeric_reading(&chosen.text, &primary.text)
            {
                *chosen = primary;
            }
        }
        Ok(())
    }

    // Primary and script readers have independent model locks. Let the caller
    // run the primary batches while one scoped helper handles script dispatch.
    // Keep the original result order for joins and orientation tie-breaking.
    #[cfg(target_os = "macos")]
    fn with_experts(
        &mut self,
        rows: &mut [Row],
        groups: usize,
        literal: bool,
        lines: &mut Vec<Line>,
        experts: impl Fn(&mut Profile) -> Result<Vec<Line>, String> + Sync,
    ) -> Result<(), String> {
        if rows.is_empty() {
            lines.extend(experts(&mut self.stats)?);
            return self.infer(rows, groups, literal, lines);
        }
        let start = lines.len();
        let (extra, timing) = std::thread::scope(|scope| {
            let read = || {
                let mut timing = Profile::default();
                experts(&mut timing).map(|extra| (extra, timing))
            };
            let Ok(helper) = std::thread::Builder::new().spawn_scoped(scope, read) else {
                let extra = read()?;
                self.infer(rows, groups, literal, lines)?;
                return Ok(extra);
            };
            let primary = self.infer(rows, groups, literal, lines);
            let extra = helper.join().map_err(|_| "Script worker panicked")??;
            primary?;
            Ok::<_, String>(extra)
        })?;
        self.stats.expert_us += timing.expert_us;
        self.stats.windows += timing.windows;
        self.stats.batches += timing.batches;
        if self.stats.windows > 2 * MAX_LINES {
            return Err("Too many recognition windows. Read a smaller area.".into());
        }
        let n = extra.len();
        lines.extend(extra);
        lines[start..].rotate_right(n);
        Ok(())
    }

    fn infer(
        &mut self,
        rows: &mut [Row],
        n_groups: usize,
        literal: bool,
        lines: &mut Vec<Line>,
    ) -> Result<(), String> {
        let mut groups = vec![Vec::new(); n_groups];
        self.stats.windows += rows.len();
        if self.stats.windows > 2 * MAX_LINES {
            return Err("Too many recognition windows. Read a smaller area.".into());
        }
        let before = Instant::now();
        rows.sort_unstable_by_key(|r| r.pixels.width);
        self.stats.prepare_us += micros(before);
        let mut rest = &rows[..];
        while !rest.is_empty() {
            let ready = if self.scratch.is_some() {
                &rest[..1]
            } else {
                rest
            };
            let before = Instant::now();
            let lanes = self.device.lanes();
            #[cfg(target_os = "macos")]
            let (offsets, pitch) = if lanes > 0 {
                crate::coreml::pack(
                    lanes,
                    self.device.packed_widths(),
                    ready.iter().map(|r| &r.pixels),
                    &mut self.batch,
                )
            } else {
                (Vec::new(), 0)
            };
            #[cfg(not(target_os = "macos"))]
            let (offsets, pitch): (Vec<usize>, usize) = (Vec::new(), 0);
            let plan = if lanes > 0 {
                Batch {
                    used: offsets.len(),
                    count: lanes,
                    width: pitch,
                }
            } else {
                Batch::next(ready, self.device.compute())
            };
            let (next, pending) = rest.split_at(plan.used);
            if lanes == 0 {
                plan.pack(next, &mut self.batch);
            }
            self.stats.prepare_us += micros(before);
            let before = Instant::now();
            let selected = self.engine.predict(
                self.device,
                &self.batch,
                plan.count,
                plan.width,
                &mut self.logits,
                self.scratch.as_deref_mut(),
            )?;
            let Some(device) = selected else {
                // A failed packed prediction must be repacked for the CPU.
                self.device = &self.engine.primary;
                continue;
            };
            self.device = device;
            rest = pending;
            self.stats.device = self.device.compute();
            self.stats.predict_us += micros(before);
            self.stats.batches += 1;
            let before = Instant::now();
            for (index, row) in next.iter().enumerate() {
                let pixels = &row.pixels;
                let start = offsets
                    .get(index)
                    .copied()
                    .unwrap_or(index * (plan.width / 4))
                    * ALPHABET.len();
                let scores = &self.logits[start..][..(pixels.width / 4) * ALPHABET.len()];
                if let Some(i) = row.group {
                    groups[i].push((pixels, scores.to_vec()));
                } else if let Some(line) = decode::line(scores, pixels, literal) {
                    #[cfg(target_os = "macos")]
                    let line = crate::inline::currency::resolve(line, pixels, literal);
                    lines.push(line);
                }
            }
            self.stats.decode_us += micros(before);
        }
        let before = Instant::now();
        lines.extend(
            groups
                .into_iter()
                .filter_map(|parts| preprocess::rejoin(parts, literal)),
        );
        self.stats.decode_us += micros(before);
        Ok(())
    }
}

fn append_strips(strips: Vec<orientation::Strip>, rows: &mut Vec<Row>, stats: &mut Profile) {
    stats.expert_regions[0] += strips.len();
    rows.extend(strips.into_iter().map(|strip| Row {
        pixels: strip.pixels,
        group: None,
    }));
}

struct Row {
    pixels: Prepared,
    group: Option<usize>,
}

struct Batch {
    used: usize,
    count: usize,
    width: usize,
}
impl Batch {
    fn next(rows: &[Row], device: Compute) -> Self {
        // Leave a receptive-field radius of dark margin. This keeps edge
        // logits stable when other rows change the padded tensor width.
        let needed = |r: &Row| (r.pixels.width + 64).min(1024);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if matches!(device, Compute::CoreMl | Compute::CoreMlNeural) {
            let (used, count, width) = crate::coreml::plan_batch(rows, needed);
            return Self { used, count, width };
        }
        let rows = &rows[..rows.len().min(16)];
        let dynamic = matches!(device, Compute::Cpu | Compute::Metal);
        if dynamic {
            let lower = needed(&rows[0]);
            let factor = if device == Compute::Metal { 3 } else { 2 };
            let used = rows.partition_point(|r| needed(r) <= lower * factor).max(1);
            let width = needed(&rows[used - 1]).next_multiple_of(16);
            return Self {
                used,
                count: used,
                width,
            };
        }
        // Reusing a few enumerated shapes avoids repeated representation
        // changes in Core ML. Limit excess padding on CPU-only systems.
        let wants_ane = !matches!(device, Compute::CoreMlCpu);
        let base = needed(&rows[0])
            .next_power_of_two()
            .max(if wants_ane { 256 } else { 128 });
        let max_w = if wants_ane && rows.len() <= 8 {
            512.max(base)
        } else {
            base
        };
        let used = rows.partition_point(|r| needed(r) <= max_w).max(1);
        let width = needed(&rows[used - 1])
            .next_power_of_two()
            .max(if wants_ane { 256 } else { 128 });
        let count = match used {
            1 => 1,
            2..=4 => 4,
            5..=8 => 8,
            _ => 16,
        };
        Self { used, count, width }
    }

    fn pack(&self, rows: &[Row], out: &mut Vec<f32>) {
        out.clear();
        out.resize(self.count * 32 * self.width, -1.0);
        for (row, dst) in rows.iter().zip(out.chunks_exact_mut(32 * self.width)) {
            let src = &row.pixels;
            for (p, q) in src
                .data
                .chunks_exact(src.width)
                .zip(dst.chunks_exact_mut(self.width))
            {
                q[..src.width].copy_from_slice(p);
            }
        }
    }
}
