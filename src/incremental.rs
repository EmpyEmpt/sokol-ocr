//! Session-scoped OCR reuse. Only bytes in the visible frame participate, so
//! a crop can come from different row strides on successive captures.

mod counter;
mod damage;
mod live;
mod overlap;
mod preflight;
mod recent;

use crate::{Frame, Line, Rect, engine::MAX_LINES};
use damage::Plan;
use serde::Serialize;
use std::sync::Arc;

#[derive(Clone)]
struct CachedRow {
    bytes: Arc<[u8]>,
    fill: Option<Fill>,
}

#[derive(Clone, Copy)]
struct Fill {
    color: u32,
    start: usize,
    end: usize,
}

impl CachedRow {
    fn new(src: &[u8]) -> Self {
        let color = u32::from_ne_bytes(*src.first_chunk().unwrap());
        let fill = if solid(src, color) {
            Some(Fill {
                color,
                start: 0,
                end: 0,
            })
        } else {
            // On a sparse UI row only the central text strip needs a
            // second load stream. Check both margins against the fill.
            let colored = |p: &[u8; 4]| u32::from_ne_bytes(*p) != color;
            let pixels = src.as_chunks::<4>().0;
            let start = pixels.iter().position(colored).unwrap() * 4;
            let end = (pixels.iter().rposition(colored).unwrap() + 1) * 4;
            (src.len() - (end - start) >= 1024).then_some(Fill { color, start, end })
        };
        Self {
            bytes: Arc::from(src),
            fill,
        }
    }

    // Return the part that may differ, in byte offsets relative to the
    // requested span. Align the start to preserve damage block boundaries.
    fn difference(&self, x: usize, new: &[u8]) -> Option<std::ops::Range<usize>> {
        match self.fill {
            Some(Fill { color, end: 0, .. }) => (!solid(new, color)).then_some(0..new.len()),
            Some(Fill { color, start, end }) if self.bytes.len() == new.len() => {
                if !solid(&new[..start], color) || !solid(&new[end..], color) {
                    return Some(0..new.len());
                }
                let block = damage::BLOCK * 4;
                (self.bytes[start..end] != new[start..end]).then_some(start / block * block..end)
            }
            _ => (self.bytes[x..x + new.len()] != *new).then_some(0..new.len()),
        }
    }
}

// This reduction can compare an entire solid row with just one load stream.
fn solid(bytes: &[u8], color: u32) -> bool {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |bits, &p| bits | (u32::from_ne_bytes(p) ^ color))
        == 0
}

type Rows = [CachedRow];

const TOO_MANY: &str = "Too many overlapping text regions. Read a smaller area.";

/// Work actually performed during the most recent successful update.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct UpdateStats {
    /// Identical visible pixels, with no calls to the reader.
    pub unchanged: bool,
    /// The reader was asked for the entire frame.
    pub full: bool,
    /// Raw RGBA differences against the last-read reference at each pixel.
    /// A new frame size counts as all new.
    pub changed_pixels: u64,
    /// One-level RGB differences discounted during live OCR planning.
    /// These still count toward `changed_pixels`.
    pub ignored_pixels: u64,
    /// Total area passed to the reader, including a full read if the
    /// reader joined text across a crop boundary.
    pub read_pixels: u64,
    /// Number of calls to the reader.
    pub regions: usize,
    /// Lines reused from this stream, including exact history replays.
    pub reused_lines: usize,
    /// A changed numeric field was recognized from exact digit templates.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub recomposed: bool,
    /// Changed source exactly matches an earlier successful state.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub replayed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Update<'a> {
    pub lines: &'a [Line],
    pub stats: UpdateStats,
}

/// One stream of frames with the same crop, reader and recognition options.
/// Call [Self::reset] when switching streams or options. This holds one lossless
/// reference image and its recognized lines. [Self::with_counters] also
/// retains a bounded set of digit templates from this stream. Alternatively,
/// [Self::with_recent] can retain exact snapshots of a recurring label.
#[derive(Default)]
pub struct Incremental {
    bounds: Rect,
    pixels: Vec<CachedRow>,
    lines: Vec<Line>,
    stats: UpdateStats,
    // Boundaries between areas read at different times during capture jitter.
    live_regions: Vec<Rect>,
    last_region: Option<Rect>,
    preflight: Option<Box<preflight::Adaptive>>,
    counter: Option<counter::Counter>,
    recent: Option<Box<recent::Recent>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Exact,
    Dirty(Rect),
    Line,
    Live,
    Overlap,
}

impl Incremental {
    pub fn new() -> Self {
        Self::default()
    }

    /// Opt in to exact glyph templates for a changing numeric suffix,
    /// such as a counter or clock. Retains up to 256 KiB from high-confidence
    /// reads in this stream until reset. Every digit cell must match byte for
    /// byte. New shapes and changes outside that field use the supplied reader.
    /// The returned score is the weakest observed score across the sources.
    /// A composed result need not equal a new contextual model prediction.
    /// Use only with a fixed reader and known numeric data. For script
    /// routing, literal text or an ambiguous field, use [Self::new].
    pub fn with_counters() -> Self {
        Self {
            counter: Some(counter::Counter::default()),
            ..Self::default()
        }
    }

    /// Opt in to lossless history of a changing label. Reuse applies
    /// only to an exact return to an earlier visible frame. It retains
    /// up to eight changed-region snapshots and the entire recognized
    /// text of each frame, with 256 KiB for the combined pixel and OCR
    /// payload. Use a fixed reader and device. Reset on any change of
    /// source or settings, or to discard the retained pixels and text.
    pub fn with_recent() -> Self {
        Self {
            recent: Some(Box::default()),
            ..Self::default()
        }
    }

    /// Opt in to checking large frames with up to four concurrent tasks on
    /// Apple silicon Macs with at least four available hardware threads.
    /// This can help when most of a large image stays unchanged. Under
    /// contention, scheduling can cost more than an inline comparison.
    /// The session measures that cost and periodically retries after a pause.
    /// The reader stays on the caller. Every visible pixel is still checked
    /// unless the caller supplied trusted damage via [Self::update_dirty].
    pub fn with_parallel_scan(mut self) -> Self {
        if cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && std::thread::available_parallelism().is_ok_and(|n| n.get() >= 4)
        {
            self.preflight = Some(Box::default());
        }
        self
    }

    /// Release all cached pixels and text, preserving the selected mode.
    pub fn reset(&mut self) {
        let parallel = self.preflight.is_some();
        *self = if self.counter.is_some() {
            Self::with_counters()
        } else if self.recent.is_some() {
            Self::with_recent()
        } else {
            Self::default()
        };
        if parallel {
            self.preflight = Some(Box::default());
        }
    }

    /// Lines from the last successful update, or empty after a reset.
    pub fn lines(&self) -> &[Line] {
        &self.lines
    }

    pub fn stats(&self) -> UpdateStats {
        self.stats
    }

    /// Recognize a frame, or just its changed regions.
    ///
    /// The reader receives the original frame and a rectangle within it.
    /// Return line and word rectangles in **full-frame** coordinates, i.e.
    /// translate crop-local output by the rectangle's origin. Each returned
    /// line must fit in the requested rectangle. Empty results replace erased
    /// lines. An error leaves the previous frame intact.
    pub fn update<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<Update<'_>, E> {
        self.refresh(frame, Mode::Exact, read)
    }

    /// As [Self::update], with complete damage from a trusted source.
    ///
    /// The rectangles must cover **every** pixel changed since the last
    /// successful update, including changes in skipped frames. They may
    /// overlap and include unchanged pixels. An empty slice means no change.
    /// Rectangles use frame coordinates and must be nonempty and in bounds.
    /// The first frame and a changed size always get a full read.
    ///
    /// Missing damage can leave stale text. Use [Self::update] instead if
    /// coverage isn't guaranteed, e.g. after masking or resizing a capture.
    pub fn update_dirty<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        dirty: &[Rect],
        read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<Update<'_>, E> {
        let bounds = frame.bounds();
        if dirty.iter().any(|&r| r.intersection(bounds) != Some(r)) {
            return Err("Invalid OCR damage rectangle".to_owned().into());
        }
        // Scan the bounding box once even if hints overlap, so the exact
        // count of changed pixels keeps its usual meaning.
        let scan = dirty
            .iter()
            .copied()
            .reduce(damage::union)
            .unwrap_or_default();
        self.refresh(frame, Mode::Dirty(scan), read)
    }

    /// As [Self::update], but the entire input is a single text line.
    /// Any change must refresh it in full, even if it wasn't recognized before.
    pub fn update_line<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<Update<'_>, E> {
        self.refresh(frame, Mode::Line, read)
    }

    /// Opt in to ScreenCaptureKit color-rounding tolerance for live OCR.
    ///
    /// Only widespread one-level RGB variation on opaque pixels is eligible.
    /// The comparison stays exact for local-only updates, alpha and larger
    /// changes. A new edge on a flat fill still triggers a read. Outside read
    /// regions the reference is never advanced, bounding cumulative drift.
    /// A noise-only update has zero reader calls but is not byte-identical.
    /// Do not use this for masking, redaction or pixel equality checks.
    pub fn update_live<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<Update<'_>, E> {
        self.refresh(frame, Mode::Live, read)
    }

    fn refresh<'f, E: From<String>>(
        &mut self,
        frame: Frame<'f>,
        mode: Mode,
        mut read: impl FnMut(Frame<'f>, Rect) -> Result<Vec<Line>, E>,
    ) -> Result<Update<'_>, E> {
        frame.validate()?;
        let bounds = frame.bounds();
        let mut prefetched = None;
        let mut discarded = 0;
        let plan = if self.bounds == bounds
            && mode == Mode::Overlap
            && let Some(local) = self.predict(frame, &mut read, &mut prefetched, &mut discarded)
        {
            local
        } else if self.bounds == bounds {
            let history =
                matches!(mode, Mode::Live | Mode::Overlap).then_some(self.live_regions.as_slice());
            // A live read can leave a composite reference. The caller's
            // damage only describes changes from the last input frame.
            let scan = match mode {
                Mode::Dirty(r) if self.stats.ignored_pixels == 0 => r,
                _ => bounds,
            };
            Plan::between(
                frame,
                &self.pixels,
                &self.lines,
                mode == Mode::Line,
                history,
                scan,
                self.preflight.as_deref_mut(),
            )
        } else {
            Plan::full(bounds, bounds.area())
        };
        let mut stats = UpdateStats {
            unchanged: plan.changed_pixels == 0,
            full: plan.regions == [bounds],
            changed_pixels: plan.changed_pixels,
            ignored_pixels: plan.ignored_pixels,
            regions: usize::from(discarded > 0),
            read_pixels: discarded,
            reused_lines: self.lines.len(),
            ..UpdateStats::default()
        };
        let exact_history = self.bounds == bounds
            && mode != Mode::Line
            && self.stats.ignored_pixels == 0
            && plan.ignored_pixels == 0;
        if exact_history
            && let Some(cache) = &mut self.recent
            && cache.replay(frame, &plan, &self.pixels, &mut self.lines)
        {
            self.commit_pixels(frame, &[plan.damage]);
            stats.full = false;
            stats.replayed = true;
            stats.reused_lines = self.lines.len();
        } else if !plan.regions.is_empty() {
            // Complete every read before committing any part of the update.
            let mut fetch = |region: Rect| -> Result<Vec<Line>, E> {
                let lines = prefetched.take().unwrap_or_else(|| read(frame, region))?;
                if lines.len() > MAX_LINES {
                    return Err(TOO_MANY.to_owned().into());
                }
                if lines
                    .iter()
                    .any(|l| l.rect.intersection(region) != Some(l.rect))
                {
                    return Err("OCR returned an invalid line rectangle for this region"
                        .to_owned()
                        .into());
                }
                stats.regions += 1;
                stats.read_pixels += region.area();
                Ok(lines)
            };
            let mut fresh = if let Some(line) = self
                .counter
                .as_ref()
                .and_then(|c| c.recognize(frame, &plan, &self.lines))
            {
                stats.recomposed = true;
                stats.full = false;
                vec![line]
            } else if stats.full {
                fetch(bounds)?
            } else {
                // Ignore neighbors and fragments seen only in the context
                // margin. Their untouched originals remain in the cache.
                let mut lines = Vec::new();
                for &region in &plan.regions {
                    lines.extend(fetch(region)?.into_iter().filter(|l| plan.owns(l.rect)));
                }
                lines
            };
            if !stats.full && fresh.len() <= MAX_LINES && plan.conflicts(&self.lines, &fresh) {
                fresh = fetch(bounds)?;
                stats.full = true;
                stats.recomposed = false;
            }

            // Apply the same limits as whole-frame detection. A stream of
            // small insertions must not accumulate an unbounded line cache.
            let kept = self
                .lines
                .iter()
                .zip(&plan.replace)
                .filter(|&(_, replace)| !stats.full && !replace)
                .map(|(line, _)| line);
            stats.reused_lines = kept.clone().count();
            if stats.reused_lines + fresh.len() > MAX_LINES
                || kept.chain(&fresh).map(|l| l.rect.area()).sum::<u64>() > bounds.area() * 4
            {
                return Err(TOO_MANY.to_owned().into());
            }
            if !stats.recomposed
                && let Some(counter) = &mut self.counter
            {
                if self.bounds != bounds || mode == Mode::Line || stats.ignored_pixels > 0 {
                    *counter = counter::Counter::default();
                }
                if mode != Mode::Line && stats.ignored_pixels == 0 {
                    counter.remember(frame, &plan, &self.lines, &fresh);
                }
            }
            if exact_history && let Some(cache) = &mut self.recent {
                cache.remember(&self.pixels, &self.lines, &plan);
            }
            if stats.full {
                self.lines = fresh;
            } else {
                let mut replace = plan.replace.iter();
                self.lines.retain(|_| replace.next() == Some(&false));
                self.lines.extend(fresh);
            }
            sort_lines(&mut self.lines);
            if stats.full {
                stats.ignored_pixels = 0;
                self.commit_pixels(frame, &[bounds]);
            } else if stats.recomposed || (stats.ignored_pixels == 0 && plan.regions.len() == 1) {
                // With one exact edit the context did not change. On live
                // color jitter keep the full refreshed region as before.
                self.commit_pixels(frame, &[plan.damage]);
            } else {
                self.commit_pixels(frame, &plan.regions);
            }
        }
        if stats.ignored_pixels == 0 {
            self.live_regions.clear();
        } else {
            for &region in &plan.regions {
                self.live_regions
                    .retain(|&old| old.intersection(region) != Some(old));
                self.live_regions.push(region);
            }
        }
        if !exact_history && let Some(cache) = &mut self.recent {
            **cache = recent::Recent::default();
        }
        if !stats.unchanged {
            // The predictor scans complete rows. Distant fields in the
            // same toolbar can therefore share a prediction. A tall union
            // would serially rescan much of the frame on the next miss.
            self.last_region = if stats.full || stats.ignored_pixels != 0 {
                None
            } else {
                plan.regions
                    .iter()
                    .copied()
                    .reduce(damage::union)
                    .filter(|r| plan.regions.len() == 1 || r.height <= bounds.height / 4)
            };
        }
        self.stats = stats;
        Ok(Update {
            lines: &self.lines,
            stats: self.stats,
        })
    }

    fn commit_pixels(&mut self, frame: Frame<'_>, regions: &[Rect]) {
        let row = frame.width as usize * 4;
        if regions == [frame.bounds()] {
            self.bounds = frame.bounds();
            self.pixels.clear();
            self.pixels.reserve(frame.height as usize);
            // Flat backgrounds and vertical dividers often repeat over
            // hundreds of rows. Share only byte-identical visible pixels.
            for src in frame
                .pixels
                .chunks(frame.stride)
                .take(frame.height as usize)
            {
                let src = &src[..row];
                let data = match self.pixels.last() {
                    Some(last) if last.bytes.as_ref() == src => last.clone(),
                    _ => CachedRow::new(src),
                };
                self.pixels.push(data);
            }
            return;
        }

        // Copy on write only where the reference actually changed. Keep
        // stride padding and unrelated live jitter out of the reference.
        for r in regions {
            let x = r.x as usize * 4;
            let width = r.width as usize * 4;
            for y in r.y as usize..r.bottom() as usize {
                let src = y * frame.stride + x;
                let src = &frame.pixels[src..src + width];
                let old = &mut self.pixels[y];
                if &old.bytes[x..x + width] != src {
                    // An edit inside an existing text strip leaves the
                    // margins intact. Widen it conservatively for other edits.
                    if let Some(fill) = &mut old.fill {
                        fill.start = if fill.end == 0 { x } else { fill.start.min(x) };
                        fill.end = fill.end.max(x + width);
                    }
                    Arc::make_mut(&mut old.bytes)[x..x + width].copy_from_slice(src);
                    if y > 0 && self.pixels[y].bytes == self.pixels[y - 1].bytes {
                        self.pixels[y] = self.pixels[y - 1].clone();
                    }
                }
            }
        }
    }
}

pub(crate) fn sort_lines(lines: &mut [Line]) {
    sort_reading_order(lines, |line| line.rect);
    crate::order::sort(lines);
}

/// Read top-to-bottom, then left-to-right within a visual row. Anchor rows
/// on the first center to prevent a chain of near-overlaps joining paragraphs.
/// Both sorts use ordinary total keys; vertical proximity is not transitive.
pub(crate) fn sort_reading_order<T>(items: &mut [T], rect: impl Fn(&T) -> Rect) {
    let center = |r: Rect| u64::from(r.y) * 2 + u64::from(r.height);
    // A standalone dash in a table has only one or two pixels of ink at
    // 1×. Its width estimates the em size better than the stroke thickness.
    // This affects the grouping tolerance alone, never the emitted bounds.
    let row_height = |r: Rect| {
        if r.height <= 7 && (5..=64).contains(&r.width) && r.width >= 3 * r.height {
            r.width.min(6 * r.height)
        } else {
            r.height
        }
    };
    items.sort_unstable_by_key(|item| {
        let r = rect(item);
        (center(r), r.x, r.y, r.width)
    });
    let mut rest = items;
    while let Some(first) = rest.first() {
        let a = rect(first);
        let n = 1 + rest[1..]
            .iter()
            .take_while(|item| {
                let b = rect(item);
                center(b) - center(a) <= u64::from(row_height(a).min(row_height(b)))
            })
            .count();
        let (row, tail) = rest.split_at_mut(n);
        row.sort_unstable_by_key(|item| {
            let r = rect(item);
            (r.x, r.y, r.width, r.height)
        });
        rest = tail;
    }
}
