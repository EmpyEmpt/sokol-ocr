//! Optional retries on uncertain document rows. Each transformed view is
//! read by the same Sokol engine, without external services or label data.
use crate::{Engine, Frame, Line, Options, Profile, Rect, preprocess};
use std::time::Instant;

#[cfg(target_os = "macos")]
#[path = "document_script.rs"]
mod script;

// Keep each temporary row inside the image format's limits, and below
// 1.5M pixels even for a single wide, 192-pixel-tall crop.
const BUDGET: u32 = 1_500_000;
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum View {
    Wide,
    Stretch,
    Small,
    SmallSharp,
    Tall,
}

impl View {
    fn height(self) -> u8 {
        match self {
            Self::Wide | Self::Stretch => 24,
            Self::Small | Self::SmallSharp => 20,
            Self::Tall => 28,
        }
    }

    fn width(self, r: Rect) -> u32 {
        if self == Self::Stretch {
            (3 * r.width).div_ceil(2)
        } else if self == Self::Wide {
            (r.width * 115 + 50) / 100
        } else {
            r.width
        }
    }
}

// Ignore the extreme tails of the luminance histogram. Sample the horizontal
// boundaries to pick polarity, preserving ink in either light or dark pages.
fn monochrome(frame: Frame<'_>, r: Rect) -> Vec<u8> {
    let w = r.width as usize;
    let row = frame.crop(r).expect("validated line rectangle");
    let mut gray = Vec::with_capacity(r.area() as usize);
    let mut counts = [0usize; 256];
    let mut border = [0usize; 256];
    for y in 0..r.height as usize {
        let i = y * row.stride;
        for px in row.pixels[i..i + 4 * w].as_chunks::<4>().0 {
            let v = (54 * px[0] as u32 + 183 * px[1] as u32 + 19 * px[2] as u32 + 128) / 256;
            let v = (v * px[3] as u32 + 255 * (255 - px[3] as u32) + 127) / 255;
            gray.push(v as u8);
            counts[v as usize] += 1;
            if y == 0 || y + 1 == r.height as usize {
                border[v as usize] += 1;
            }
        }
    }
    let quantile = |bins: &[usize]| {
        let mut left = gray.len() / 80;
        bins.iter()
            .position(|&n| {
                if left < n {
                    true
                } else {
                    left -= n;
                    false
                }
            })
            .unwrap()
    };
    let low = quantile(&counts);
    counts.reverse();
    let high = 255 - quantile(&counts);
    if high < low + 18 {
        return preprocess::make_mask(frame, r);
    }
    let white = border[..(low + high) / 2].iter().sum::<usize>() < w;
    for v in &mut gray {
        let n = (*v as usize).clamp(low, high);
        *v = ((if white { high - n } else { n - low }) * 255 / (high - low)) as u8;
    }
    gray
}

// Suppress faint antialiasing and compression halos. Horizontal scaling
// also shifts narrow strokes relative to the CTC sampling grid.
fn gamma(ink: &mut [u8]) {
    let peak = preprocess::ink_level(ink);
    if peak == 0 {
        return;
    }
    let table: [u8; 256] = std::array::from_fn(|i| {
        let p = (i as f32 / peak as f32).min(1.);
        (255. * p * p + 0.5) as u8
    });
    for v in ink {
        *v = table[*v as usize];
    }
}

fn place(ink: &[u8], r: Rect, dst: Rect, atlas: &mut [u8], stride: usize) {
    let axis = preprocess::sample_axis(r.width as usize, dst.width as usize);
    for (dy, source) in ink.chunks_exact(r.width as usize).enumerate() {
        let offset = (dst.y as usize + dy) * stride + dst.x as usize * 4;
        for (pixel, &(a, b, t)) in atlas[offset..offset + dst.width as usize * 4]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&axis)
        {
            let v = (source[a] as f32 * (1. - t) + source[b] as f32 * t + 0.5) as u8;
            pixel.copy_from_slice(&[v, v, v, 255]);
        }
    }
}
fn restore(area: Rect, source: Rect, target: Rect) -> Option<Rect> {
    let p = area.intersection(source)?;
    let left = ((p.x - source.x) * target.width + source.width / 2) / source.width;
    let stop = (((p.right() - source.x) * target.width + source.width / 2) / source.width)
        .min(target.width);
    let start = left.min(stop.saturating_sub(1));
    Some(Rect::new(
        target.x + start,
        target.y + p.y - source.y,
        (stop - start).max(1),
        p.height,
    ))
}
fn add(out: &mut Profile, p: Profile) {
    if p.batches != 0 {
        out.device = p.device;
    }
    out.prepare_us += p.prepare_us;
    out.predict_us += p.predict_us;
    out.decode_us += p.decode_us;
    out.route_us += p.route_us;
    out.expert_us += p.expert_us;
    for (a, b) in out.expert_regions.iter_mut().zip(p.expert_regions) {
        *a += b;
    }
    out.windows += p.windows;
    out.batches += p.batches;
}

// Restrict retries to text. Icon fragments and short numeric fields
// can look artificially certain after contrast enhancement.
fn prose(text: &str) -> bool {
    let (mut letters, mut digits) = (0, 0);
    for ch in text.chars() {
        letters += usize::from(ch.is_alphabetic());
        digits += usize::from(ch.is_numeric());
    }
    letters >= 3 && letters >= digits
}

// Estimate advance in fifths of a line height. Connected and combining
// scripts break this estimate, so leave their original retries alone.
fn condensed(text: &str, rect: Rect) -> bool {
    let mut units = 0u64;
    for c in text.chars() {
        units += match c as u32 {
            0x0590..=0x0fff => return false,
            0x3040..=0x30ff | 0x3400..=0x9fff | 0xac00..=0xd7af => 5,
            _ if c.is_whitespace() => 1,
            _ => 3,
        };
    }
    25 * u64::from(rect.width) <= 4 * u64::from(rect.height) * units
}

struct Job {
    index: usize,
    rect: Rect,
    view: View,
    confidence: f32,
    length: usize,
}

fn plan(frame: Frame<'_>, lines: &[Line]) -> Vec<Job> {
    let mut work = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let rect = line.rect;
        let confidence = line.confidence;
        if confidence >= 0.985
            || !(4..=192).contains(&rect.height)
            || !(5..=6144).contains(&rect.width)
            || frame.crop(rect).is_none()
            || !prose(&line.text)
        {
            continue;
        }
        let length = line.text.chars().count();
        let mut push = |view| {
            work.push(Job {
                index,
                rect,
                view,
                confidence,
                length,
            })
        };
        // Preserve faint strokes in condensed print. Horizontal expansion
        // separates characters that otherwise share a CTC emission step.
        // Cap the width so the largest strip remains below the atlas budget.
        if rect.width <= 4800 && confidence < 0.96 && length >= 6 && condensed(&line.text, rect) {
            push(View::Stretch);
        }
        push(View::Wide);
        push(View::Small);
        if confidence < 0.96 {
            push(View::SmallSharp);
        }
        if confidence < 0.90 {
            push(View::Tall);
        }
    }
    // Batch rows of a common target height, longest first. Keep both
    // small views of the same row adjacent for shared luminance work.
    work.sort_unstable_by_key(|j| {
        (
            match j.view {
                View::Wide | View::Stretch => 0,
                View::Small | View::SmallSharp => 1,
                View::Tall => 2,
            },
            std::cmp::Reverse(j.view.width(j.rect)),
            j.index,
            j.view,
        )
    });
    work
}

// A higher glyph confidence cannot resolve paragraph direction when
// both readings contain the very same words in different orders.
fn mixed_direction(text: &str) -> bool {
    if text.is_ascii() || !text.contains(' ') {
        return false;
    }
    let mut rtl = false;
    let mut other = false;
    for ch in text.chars().filter(|ch| ch.is_alphabetic()) {
        if ('\u{0590}'..='\u{06ff}').contains(&ch) {
            rtl = true;
        } else {
            other = true;
        }
        if rtl && other {
            return true;
        }
    }
    false
}

fn permutation(old: &str, new: &str) -> bool {
    if old.len() != new.len() || old == new {
        return false;
    }
    let mut a = old.split_whitespace().collect::<Vec<_>>();
    let mut b = new.split_whitespace().collect::<Vec<_>>();
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

// Require a large relative reduction in uncertainty. Repeated views of the
// same string do not raise its confidence. Reject very short fragments.
fn replace(current: &mut Line, mut next: Line, slot: Rect, job: &Job) {
    if next.confidence <= current.confidence
        || next.confidence < 0.89
        || (job.confidence >= 0.9 && 1. - next.confidence > 0.4 * (1. - job.confidence))
        || next.text == current.text
        || next.text.chars().count() * 5 < job.length * 4
        || !prose(&next.text)
    {
        return;
    }
    next.rect = current.rect;
    for word in &mut next.words {
        let Some(r) = restore(word.rect, slot, current.rect) else {
            return;
        };
        word.rect = r;
    }
    *current = next;
}

fn retry(
    engine: &Engine,
    frame: Frame<'_>,
    lines: &mut [Line],
    stats: &mut Profile,
) -> Result<(), String> {
    let work = plan(frame, lines);
    let mut rest = work.as_slice();
    while let Some(first) = rest.first() {
        let start = Instant::now();
        let pitch = first.view.width(first.rect) + 4;
        let mut height = 2;
        let mut strips = Vec::new();
        // Pack by descending width to bound temporary storage even when the
        // page contains very uneven text lengths. Leave a blank exterior so
        // foreground estimation cannot borrow a nearby row.
        for job in rest.iter().take(128) {
            let h = job.rect.height;
            if job.view.height() != first.view.height()
                || (!strips.is_empty() && pitch * (height + h + 4) > BUDGET)
            {
                break;
            }
            strips.push(Rect::new(2, height, job.view.width(job.rect), h));
            height += h + 4;
        }
        let (block, next) = rest.split_at(strips.len());
        rest = next;
        let stride = pitch as usize * 4;
        let mut pixels = vec![0u8; stride * height as usize];
        for p in pixels.as_chunks_mut::<4>().0 {
            p[3] = 255;
        }
        let mut last = None;
        let mut ink = Vec::new();
        for (job, &slot) in block.iter().zip(&strips) {
            if Some(job.index) != last {
                ink = monochrome(frame, job.rect);
            }
            if !matches!(job.view, View::Small | View::Stretch) {
                gamma(&mut ink);
            }
            place(&ink, job.rect, slot, &mut pixels, stride);
            last = (job.view == View::Small).then_some(job.index);
        }
        let mut atlas = Frame::new(&pixels, pitch, height, stride)?;
        atlas.ink_pixels = first.view.height();
        stats.prepare_us += start.elapsed().as_micros() as u64;
        let (answers, p) = engine.regions_profile(atlas, &strips, Options::default())?;
        add(stats, p);
        for answer in answers {
            let i = strips.partition_point(|r| r.bottom() <= answer.rect.y);
            let Some(&strip) = strips.get(i) else {
                continue;
            };
            if strip.intersection(answer.rect) != Some(answer.rect) {
                continue;
            }
            let job = &block[i];
            replace(&mut lines[job.index], answer, strip, job);
        }
    }
    Ok(())
}

impl Engine {
    /// Refine uncertain horizontal rows in their original frame coordinates.
    /// Call once after recognition and before projecting a corrected frame
    /// back to the source page. Skip this step for literal or line requests.
    /// Retains every input line rectangle and adds retry costs to the profile.
    pub fn document_revisit(
        &self,
        frame: Frame<'_>,
        lines: &mut [Line],
        stats: &mut Profile,
    ) -> Result<(), String> {
        frame.validate()?;
        let start = Instant::now();
        let original: Vec<_> = lines
            .iter()
            .enumerate()
            .filter(|(_, line)| line.confidence < 0.985 && mixed_direction(&line.text))
            .map(|(i, line)| (i, line.clone()))
            .collect();
        retry(self, frame, lines, stats)?;
        #[cfg(target_os = "macos")]
        if let Some(packs) = &self.packs {
            script::recover(packs, frame, lines, stats)?;
        }
        // Compare only final readings. A temporary hypothesis can still
        // change its writing direction when a misread glyph is repaired.
        for (i, line) in original {
            if permutation(&line.text, &lines[i].text) {
                lines[i] = line;
            }
        }
        stats.total_us += start.elapsed().as_micros() as u64;
        Ok(())
    }

    /// Read supplied document rows and revisit uncertain readings at several
    /// scales. Keeps the first pass's line count, locations and reading order.
    /// Literal and single-line requests retain the ordinary one-pass path.
    pub fn document_regions_profile(
        &self,
        frame: Frame<'_>,
        regions: &[Rect],
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        let (mut lines, mut stats) = self.regions_profile(frame, regions, options)?;
        if !options.line && !options.literal {
            self.document_revisit(frame, &mut lines, &mut stats)?;
        }
        stats.total_us = start.elapsed().as_micros() as u64;
        Ok((lines, stats))
    }
}
