//! Map one UI text line to the white-on-black, single-channel training format.
use crate::{Frame, Rect};

#[path = "long_line.rs"]
mod long_line;
pub(crate) use long_line::rejoin;
#[cfg(target_os = "macos")]
pub(crate) use long_line::rejoin_with;

const HEIGHT: usize = 32;
const PAD: usize = 6;
const MAX_WIDTH: usize = 1024;

#[derive(Debug)]
pub struct Prepared {
    /// Row-major 32 × width, with ink at +1 and background at -1.
    pub data: Vec<f32>,
    pub width: usize,
    /// Horizontal offset of this model window in the full normalized line.
    offset: usize,
    /// Tight ink bounds of the full line in the original frame.
    pub content: Rect,
    /// The corresponding interval in the full normalized line.
    pub left: usize,
    pub ink_width: usize,
}

pub(crate) mod photo;

type Pixel = [u8; 4];

fn row<'a>(frame: Frame<'a>, rect: Rect, y: u32) -> &'a [Pixel] {
    let start = y as usize * frame.stride + rect.x as usize * 4;
    frame.pixels[start..start + rect.width as usize * 4]
        .as_chunks::<4>()
        .0
}

// Color distance keeps saturated labels with little luminance contrast. Limiting
// by alpha ignores arbitrary hidden RGB in fully transparent background pixels.
#[inline]
fn contrast(p: Pixel, b: Pixel) -> u8 {
    p[0].abs_diff(b[0])
        .max(p[1].abs_diff(b[1]))
        .max(p[2].abs_diff(b[2]))
        .min(p[3].max(b[3]))
        .max(p[3].abs_diff(b[3]))
}

// A flat UI fill normally has a clear majority, even if part of the border
// touches text. Sample inside as well as outside tightly cropped lines.
fn flat_fill(frame: Frame<'_>, rect: Rect, above: u32, below: u32) -> Option<Pixel> {
    let ys = [
        above,
        rect.y,
        rect.y + rect.height / 2,
        rect.bottom() - 1,
        below,
    ];
    let step = (rect.width as usize).div_ceil(48);
    let mut samples = [0u32; 48 * 5];
    let mut used = 0;
    for y in ys {
        for &p in row(frame, rect, y).iter().step_by(step) {
            samples[used] = u32::from_ne_bytes(p);
            used += 1;
        }
    }
    let samples = &mut samples[..used];
    let first = samples[0];
    if samples.iter().filter(|&&v| v == first).count() * 2 > used {
        return Some(first.to_ne_bytes());
    }
    samples.sort_unstable();
    let mode = samples
        .chunk_by(|a, b| a == b)
        .max_by_key(|run| run.len())?;
    let bg = mode[0].to_ne_bytes();
    // In a fully tight crop antialiasing can put the true background below
    // 50% of samples. Require support at both edges for a weaker mode.
    if mode.len() * 2 > used {
        return Some(bg);
    }
    // A flat layer may be dithered by a couple of channel values.
    let near = |p| contrast(p, bg) <= 2;
    let support = samples.iter().filter(|&&v| near(v.to_ne_bytes())).count();
    let supported = |y| row(frame, rect, y).iter().step_by(step).copied().any(near);
    (support * 2 > used
        || (support * 3 > used && supported(rect.y) && supported(rect.bottom() - 1)))
    .then_some(bg)
}

fn border_at(edge: &[Pixel], x: usize) -> Pixel {
    let a = edge[x.saturating_sub(2)];
    let b = edge[x];
    let c = edge[(x + 2).min(edge.len() - 1)];
    std::array::from_fn(|i| a[i].min(b[i]).max(a[i].max(b[i]).min(c[i])))
}

// Prefer clear space just outside the text, unless the crop is flush with
// the edge of a button or panel whose exterior has a different fill.
fn border_row(frame: Frame<'_>, rect: Rect, outer: u32, inner: u32) -> u32 {
    let pairs = row(frame, rect, outer)
        .iter()
        .zip(row(frame, rect, inner))
        .step_by((rect.width as usize).div_ceil(48));
    let agreeing = pairs
        .clone()
        .filter(|&(&a, &b)| contrast(a, b) <= 6)
        .count();
    if agreeing * 2 >= pairs.len() {
        outer
    } else {
        inner
    }
}

// Some single-line crops contain more than one surface, e.g. a status
// badge on a toolbar. Use its local fill only where both horizontal edges
// agree over a band wider than a glyph.
fn local_fill(frame: Frame<'_>, rect: Rect, above: u32, below: u32, bg: Pixel, mask: &mut [u8]) {
    let top = row(frame, rect, above);
    let bottom = row(frame, rect, below);
    let w = top.len();
    let center = row(frame, rect, rect.y + rect.height / 2);
    let radius = rect.height.div_ceil(2) as usize;
    let mut x = 0;
    while x < w {
        let start = x;
        let fill = top[x];
        x += 1;
        if contrast(fill, bg) <= 4 || contrast(fill, bottom[start]) > 2 {
            continue;
        }
        while x < w && contrast(fill, top[x]) <= 2 && contrast(fill, bottom[x]) <= 2 {
            x += 1;
        }
        if x - start < rect.height.max(6) as usize || x - start == w {
            continue;
        }
        // Avoid adopting the exterior of a neighboring control that only
        // touches the top and bottom of the crop.
        if !center[start..x].iter().any(|&p| contrast(p, fill) <= 2) {
            continue;
        }
        let delta = contrast(bg, fill) as u16;
        for (dst, y) in mask.chunks_exact_mut(w).zip(rect.y..rect.bottom()) {
            let pixels = row(frame, rect, y);
            for (p, &c) in dst[start..x].iter_mut().zip(&pixels[start..x]) {
                *p = contrast(c, fill);
            }
            // Rounded corners extend past the common band. Exclude pixels
            // on the transition between the two known fills.
            let transition = |i: usize| {
                let p = pixels[i];
                let d = contrast(p, bg) as u16;
                d > 2 && d + contrast(p, fill) as u16 <= delta + 3
            };
            for i in (start.saturating_sub(radius)..start)
                .rev()
                .take_while(|&i| transition(i))
            {
                dst[i] = 0;
            }
            for i in (x..(x + radius).min(w)).take_while(|&i| transition(i)) {
                dst[i] = 0;
            }
        }
    }
}

// In a photograph the outside rows are noisy estimates of the fill. A
// foreground stroke still tends to be brighter (or darker) than either
// border. Pick the channel with the most separation and keep its polarity
// so ordinary fluctuations on the opposite side do not create false ink.
fn textured(frame: Frame<'_>, rect: Rect, above: u32, below: u32, mask: &mut [u8]) -> bool {
    let w = rect.width as usize;
    if w < 10 || rect.height < 6 {
        return false;
    }
    let edges = [row(frame, rect, above), row(frame, rect, below)];
    let step = w.div_ceil(48);
    let mut total_rough = 0;
    let mut both_varied = true;
    let mut varied_edges = 0;
    for edge in edges {
        let mut varied = 0;
        let mut change = 0;
        let mut rough = 0;
        for i in (0..w - 4).step_by(step) {
            let d = contrast(edge[i], edge[i + 4]);
            change = change.max(d);
            if d > 8 {
                varied += 1;
            }
            if contrast(edge[i], edge[i + 1]) > 8 {
                rough += 1;
            }
        }
        total_rough += rough;
        both_varied &= change >= 4 || rough > 0 || contrast(edge[0], edge[w - 1]) > 5;
        varied_edges += usize::from(varied * step * 3 >= w && rough * step * 10 >= w);
    }
    // One rough edge may be a clipped descender on a solid fill.
    if both_varied
        && let Some(ink) = photo::estimate(frame, rect)
        && ink.range >= 76
    {
        for (dst, y) in mask.chunks_exact_mut(w).zip(rect.y..rect.bottom()) {
            for (out, &p) in dst.iter_mut().zip(row(frame, rect, y)) {
                *out = ink.signal(p);
            }
        }
        return true;
    }
    if above == rect.y
        || below == rect.bottom() - 1
        || (varied_edges < 2 && total_rough * step * 6 < w)
    {
        return false;
    }
    let mut lo = [255u8; 3];
    let mut hi = [0u8; 3];
    let mut n = 0;
    let mut border = [[0u8; 96]; 3];
    for edge in edges {
        for p in edge.iter().step_by(step) {
            for i in 0..3 {
                border[i][n] = p[i];
            }
            n += 1;
        }
    }
    let skip = (rect.width * rect.height / 1024 + 1) as usize;
    for y in rect.y..rect.bottom() {
        for p in row(frame, rect, y).iter().step_by(skip) {
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
    }
    let mut best = 0;
    let mut channel = 0;
    let mut cutoff = 0;
    let mut light = false;
    for i in 0..3 {
        border[i][..n].sort_unstable();
        let trim = if varied_edges < 2 { n / 12 } else { n / 5 };
        let lower = border[i][trim];
        let upper = border[i][n - 1 - trim];
        let on_dark = hi[i].saturating_sub(upper);
        let on_light = lower.saturating_sub(lo[i]);
        if on_dark.max(on_light) > best {
            channel = i;
            best = on_dark.max(on_light);
            light = on_dark > on_light;
            cutoff = if light { upper } else { lower };
        }
    }
    if best < 42 || (varied_edges < 2 && best < 70) {
        return false;
    }
    for (dst, y) in mask.chunks_exact_mut(w).zip(rect.y..rect.bottom()) {
        for (out, &p) in dst.iter_mut().zip(row(frame, rect, y)) {
            *out = if light {
                p[channel].saturating_sub(cutoff)
            } else {
                cutoff.saturating_sub(p[channel])
            };
        }
    }
    true
}

pub(crate) fn make_mask(frame: Frame<'_>, rect: Rect) -> Vec<u8> {
    let above = rect.y.saturating_sub(1);
    let below = rect.bottom().min(frame.height - 1);
    let w = rect.width as usize;
    let mut mask = vec![0; w * rect.height as usize];
    if textured(frame, rect, above, below, &mut mask) {
        return mask;
    }
    let lines = mask.chunks_exact_mut(w).zip(rect.y..rect.bottom());
    if let Some(bg) = flat_fill(frame, rect, above, below) {
        for (dst, y) in lines {
            for (out, &p) in dst.iter_mut().zip(row(frame, rect, y)) {
                *out = contrast(p, bg);
            }
        }
        local_fill(frame, rect, above, below, bg, &mut mask);
    } else {
        // On gradients, follow the background across x and interpolate down
        // each column. A median removes isolated pixels from neighboring lines.
        let above = border_row(frame, rect, above, rect.y);
        let below = border_row(frame, rect, below, rect.bottom() - 1);
        let top = row(frame, rect, above);
        let bottom = row(frame, rect, below);
        let borders: Vec<_> = (0..w)
            .map(|x| (border_at(top, x), border_at(bottom, x)))
            .collect();
        for (dst, y) in lines {
            let t = (y - above) as i32 * 256 / (below - above).max(1) as i32;
            for ((out, &p), &(a, b)) in dst.iter_mut().zip(row(frame, rect, y)).zip(&borders) {
                let bg = std::array::from_fn(|i| {
                    ((a[i] as i32 * (256 - t) + b[i] as i32 * t + 128) >> 8) as u8
                });
                *out = contrast(p, bg).saturating_sub(1);
            }
        }
    }
    mask
}

// A high percentile of non-background samples ignores a few unusually bright
// pixels without letting broad margins dilute the contrast of a small label.
pub(crate) fn ink_level(mask: &[u8]) -> u8 {
    let mut hist = [0usize; 256];
    let mut count = 0;
    let step = (mask.len() / 4096) | 1;
    for &v in mask.iter().step_by(step) {
        if v > 3 {
            hist[v as usize] += 1;
            count += 1;
        }
    }
    // On sparse labels the sampling stride can skip every stroke in every
    // row. With too few values for the percentile, use the actual peak.
    if step > 1 && count < 32 {
        return mask.iter().copied().max().filter(|v| *v > 3).unwrap_or(0);
    }
    let mut skip = count / 32;
    for (i, &n) in hist.iter().enumerate().rev() {
        if n > skip {
            return i as u8;
        }
        skip -= n;
    }
    0
}

pub(crate) fn trim(mask: &[u8], w: usize, threshold: u8) -> Option<Rect> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, mask.len() / w, 0, 0);
    for (y, line) in mask.chunks_exact(w).enumerate() {
        if let Some(a) = line.iter().position(|v| *v >= threshold) {
            let b = line.iter().rposition(|v| *v >= threshold).unwrap();
            x0 = x0.min(a);
            x1 = x1.max(b + 1);
            y0 = y0.min(y);
            y1 = y + 1;
        }
    }
    (x1 > x0).then(|| Rect::new(x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32))
}

pub(crate) fn sample_axis(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = src as f32 / dst as f32;
    (0..dst)
        .map(|x| {
            let p = ((x as f32 + 0.5) * scale - 0.5).max(0.0);
            let i = (p as usize).min(src - 1);
            (i, (i + 1).min(src - 1), p - i as f32)
        })
        .collect()
}

fn column_peaks(src: &[u8], stride: usize, r: Rect) -> Vec<u8> {
    let mut peaks = vec![0u8; r.width as usize];
    for row in src.chunks(stride).take(r.height as usize) {
        for (col, &v) in peaks.iter_mut().zip(row) {
            *col = (*col).max(v);
        }
    }
    peaks
}

// A label can combine bright text and a much dimmer shortcut or suffix. Use
// the same gain across each connected horizontal run so faint stroke edges
// keep their shape. Bound the boost to avoid amplifying background texture.
fn column_gains(src: &[u8], stride: usize, r: Rect, peak: u8) -> Vec<f32> {
    let mut peaks = column_peaks(src, stride, r);
    let threshold = (peak / 28).max(3);
    for run in peaks.split_mut(|v| *v < threshold) {
        let level = run.iter().copied().max().unwrap_or(0);
        run.fill(if level < peak - peak / 3 {
            level.max(peak / 4)
        } else {
            peak
        });
    }
    peaks
        .into_iter()
        .map(|v| 2.0 / if v < threshold { peak } else { v } as f32)
        .collect()
}

fn resample(mask: &[u8], stride: usize, r: Rect, peak: u8, h: usize, line: &mut Prepared) {
    let w = line.ink_width;
    let xs = sample_axis(r.width as usize, w);
    let ys = sample_axis(r.height as usize, h);
    let y0 = (HEIGHT - h) / 2;
    let src = &mask[r.y as usize * stride + r.x as usize..];
    let gains = column_gains(src, stride, r, peak);
    let mut tmp = vec![0.0; r.width as usize];
    for (y, (a, b, t)) in ys.into_iter().enumerate() {
        let start = (y0 + y) * line.width + line.left;
        let dst = &mut line.data[start..start + w];
        let upper = &src[a * stride..][..tmp.len()];
        let lower = &src[b * stride..][..tmp.len()];
        for (((p, &lo), &hi), &gain) in tmp.iter_mut().zip(upper).zip(lower).zip(&gains) {
            *p = (lo as f32 * (1.0 - t) + hi as f32 * t) * gain;
        }
        for (out, &(i, j, f)) in dst.iter_mut().zip(&xs) {
            *out = (tmp[i] + (tmp[j] - tmp[i]) * f - 1.0).min(1.0);
        }
    }
}

// Look for two broad strips of the same flat fill above and below the
// label. Their overlap excludes straight strokes and rounded corners.
// Only consider this for explicit crops, never for tight detector boxes.
fn panel_interior(frame: Frame<'_>, r: Rect) -> Option<(Rect, Pixel)> {
    let third = r.height / 3;
    if third < 2 || r.width * 4 < 3 * r.height {
        return None;
    }
    let middle = Rect::new(r.x, r.y + third, r.width, r.height - 2 * third);
    let bg = flat_fill(frame, middle, middle.y, middle.bottom() - 1)?;
    let w = r.width as usize;
    let top = row(frame, r, r.y);
    let bottom = row(frame, r, r.bottom() - 1);
    let corners = [top[0], top[w - 1], bottom[w - 1], bottom[0]];
    // Require two adjacent corners of a contrasting exterior color.
    if !(0..4).any(|i| corners[i] == corners[(i + 1) % 4] && contrast(corners[i], bg) > 3) {
        return None;
    }

    let padding = |from_bottom: bool| {
        let mut best = None;
        let mut span = 2 * w / 3;
        for i in 0..third {
            let y = if from_bottom {
                r.bottom() - 1 - i
            } else {
                r.y + i
            };
            let line = row(frame, r, y);
            if contrast(line[w / 2], bg) > 2 {
                continue;
            }
            let left = line[..w / 2]
                .iter()
                .rposition(|&p| contrast(p, bg) > 2)
                .map_or(0, |i| i + 1);
            let right = line[w / 2..]
                .iter()
                .position(|&p| contrast(p, bg) > 2)
                .map_or(w, |i| i + w / 2);
            if right - left > span {
                best = Some((left as u32, right as u32, y));
                span = right - left;
                if span == w {
                    break;
                }
            }
        }
        best
    };
    let (a, b, y0) = padding(false)?;
    let (c, d, y1) = padding(true)?;
    let left = a.max(c);
    let width = b.min(d) - left;
    // The corner radius is at most half the height. A wider exclusion
    // may contain an adjacent label on a different fill.
    let radius = r.height.div_ceil(2);
    if left > radius || r.width - b.min(d) > radius {
        return None;
    }
    (width * 3 > 2 * r.width).then(|| (Rect::new(r.x + left, y0, width, y1 - y0 + 1), bg))
}

// A user-supplied line can contain complete badges surrounded by whitespace.
// Inspect each connected span of columns independently so changing the fill
// within a badge cannot erase an adjacent word.
fn enclosed_controls(frame: Frame<'_>, rect: Rect, mask: &mut [u8]) {
    let w = rect.width as usize;
    let peaks = column_peaks(mask, w, rect);
    let mut x = 0;
    while x < w {
        if peaks[x] <= 3 {
            x += 1;
            continue;
        }
        let start = x;
        while x < w && peaks[x] > 3 {
            x += 1;
        }
        if start == 0 || x == w || x - start < 6 {
            continue;
        }
        let present = |row: &[u8]| row[start..x].iter().any(|&v| v > 3);
        let rows = mask.chunks_exact(w);
        let Some(first) = rows.clone().position(present) else {
            continue;
        };
        let Some(last) = rows.clone().rposition(present) else {
            continue;
        };
        if first == 0 || last + 1 == rect.height as usize {
            continue;
        }
        let candidate = Rect::new(
            rect.x + start as u32,
            rect.y + first as u32,
            (x - start) as u32,
            (last - first + 1) as u32,
        );
        let Some((inner, fill)) = panel_interior(frame, candidate) else {
            continue;
        };
        // A single thick glyph can also have flat horizontal strokes.
        // Narrow panels need ink stronger than their fill. In wide buttons,
        // reversed text may even have the same color as the exterior.
        let outside = row(frame, rect, candidate.y)[start - 1];
        let tint = contrast(outside, fill);
        if tint <= 3 {
            continue;
        }
        let stronger = peaks[start..x].iter().any(|&v| v > tint.saturating_add(3));
        if !stronger
            && (candidate.width <= candidate.height
                || !(inner.y..inner.bottom())
                    .any(|y| row(frame, inner, y).iter().any(|&p| contrast(p, fill) > 3)))
        {
            continue;
        }
        let left = (inner.x - rect.x) as usize;
        for (y, dst) in mask
            .chunks_exact_mut(w)
            .enumerate()
            .take(last + 1)
            .skip(first)
        {
            dst[start..x].fill(0);
            let py = rect.y + y as u32;
            if (inner.y..inner.bottom()).contains(&py) {
                for (p, &c) in dst[left..].iter_mut().zip(row(frame, inner, py)) {
                    *p = contrast(c, fill);
                }
            }
        }
    }
}

// A confirmed control may also have an icon. Keep the outline for layout
// analysis so the detector sees complete components at the control edges.
// Only narrow the interior for a single clear label, keeping space on both
// sides for punctuation and preserving the full height for accents.
fn control_label(frame: Frame<'_>, crop: Rect, interior: Rect) -> Option<Rect> {
    let labels = crate::layout::detect(frame.crop(crop)?).ok()?;
    let [label] = labels.as_slice() else {
        return None;
    };
    let label = label.translated(crop.x, crop.y);
    if label.width < 2 * label.height
        || 3 * label.height < interior.height
        || label.intersection(interior) != Some(label)
    {
        return None;
    }
    let pad = label.height.div_ceil(2);
    let left = label.x.saturating_sub(pad).max(interior.x);
    let right = (label.right() + pad).min(interior.right());
    Some(Rect::new(left, interior.y, right - left, interior.height))
}

fn line_region(frame: Frame<'_>, rect: Rect) -> Rect {
    // A tall, tightly cropped glyph may itself have two horizontal bars.
    if rect.width < rect.height {
        return rect;
    }
    match panel_interior(frame, rect) {
        Some((interior, _)) => control_label(frame, rect, interior).unwrap_or(interior),
        None => rect,
    }
}

fn padded_width(ink_width: usize) -> usize {
    (ink_width + PAD * 2).next_multiple_of(4).max(16)
}

/// Return one ordinary input or overlapping, stride-aligned model windows.
pub(crate) fn prepare_parts(frame: Frame<'_>, rect: Rect, line: bool) -> Vec<Prepared> {
    if frame.validate().is_err() {
        return Vec::new();
    }
    let Some(rect) = frame.bounds().intersection(rect) else {
        return Vec::new();
    };
    let rect = if line { line_region(frame, rect) } else { rect };
    normalize(frame, rect, line)
        .map(long_line::split)
        .unwrap_or_default()
}

fn normalize(frame: Frame<'_>, rect: Rect, line: bool) -> Option<Prepared> {
    let mut mask = make_mask(frame, rect);
    if line {
        enclosed_controls(frame, rect, &mut mask);
    }
    normalize_scaled(&mask, rect, frame.ink_pixels as usize)
}

/// Normalize an already segmented strip, including deskewed text for
/// which the original frame no longer has a rectangular pixel mapping.
pub(crate) fn normalize_mask(mask: &[u8], rect: Rect) -> Option<Prepared> {
    normalize_scaled(mask, rect, 24)
}

fn normalize_scaled(mask: &[u8], rect: Rect, h: usize) -> Option<Prepared> {
    if rect.is_empty() || rect.area() != mask.len() as u64 {
        return None;
    }
    let stride = rect.width as usize;
    let peak = ink_level(mask);
    if peak == 0 {
        return None;
    }
    let r = trim(mask, stride, (peak / 28).max(3))?;
    let content = r.translated(rect.x, rect.y);
    let h = h.clamp(16, 30);
    let ink_width = ((r.width as usize * h + r.height as usize / 2) / r.height as usize)
        .clamp(1, long_line::LINE_LIMIT - PAD * 2);
    let width = padded_width(ink_width);
    let mut line = Prepared {
        data: vec![-1.0; HEIGHT * width],
        width,
        offset: 0,
        content,
        left: PAD,
        ink_width,
    };
    resample(mask, stride, r, peak, h, &mut line);
    Some(line)
}
