//! Optional crop route. Look for a few horizontal bands of text before running
//! a detector trained for full pages. Inputs without a clear arrangement of
//! rows use the normal page path. A weak, isolated guess on artwork is
//! suppressed without re-running detection or changing any decoded text.
use sokol_ocr::{Engine, Frame, Line, Options, Profile, Rect};
use std::time::Instant;

pub(crate) struct Read {
    pub route: &'static str,
    pub straightened: bool,
    pub lines: Vec<Line>,
    pub profile: Profile,
}

type Pixel = [u8; 4];

fn row(frame: Frame<'_>, y: usize) -> &[Pixel] {
    let i = frame.stride * y;
    frame.pixels[i..i + frame.width as usize * 4]
        .as_chunks::<4>()
        .0
}

fn diff(a: Pixel, b: Pixel) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .min(a[3].max(b[3]))
        .max(a[3].abs_diff(b[3]))
}

fn percentile(bins: &[u32], k: u32) -> u8 {
    let mut count = 0;
    bins.iter()
        .position(|v| {
            count += v;
            count > k
        })
        .unwrap_or(255) as u8
}

// If an uneven outside border spans several tones, look for a common ink
// brighter or darker than those tones. Preserve the crop's original polarity
// until there is enough separation to isolate lettering from the backdrop.
fn foreground(frame: Frame<'_>) -> Option<Vec<u8>> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if h < 16 || w < 12 || w > 12 * h || w * h > 180_000 {
        return None;
    }
    let mut border = [[0u32; 256]; 3];
    let mut n = 0u32;
    for y in 0..h {
        let line = row(frame, y);
        let sample = if y == 0 || y == h - 1 { 1 } else { w - 1 };
        for p in line.iter().step_by(sample) {
            if p[3] < 250 {
                return None;
            }
            for c in 0..3 {
                border[c][p[c] as usize] += 1;
            }
            n += 1;
        }
    }
    let low: [u8; 3] = std::array::from_fn(|c| percentile(&border[c], n / 96));
    let high: [u8; 3] = std::array::from_fn(|c| percentile(&border[c], n - 1 - n / 96));
    if (0..3).all(|c| high[c] - low[c] < 16) {
        return None;
    }
    let mut hist = [[0u32; 256]; 3];
    let step = ((w * h) / 4096) | 1;
    let mut count = 0;
    for y in 0..h {
        for p in row(frame, y).iter().skip(y % step).step_by(step) {
            if p[3] < 250 {
                return None;
            }
            for c in 0..3 {
                hist[c][p[c] as usize] += 1;
            }
            count += 1;
        }
    }
    let (mut best, mut channel, mut base, mut sign) = (0, 0, 0, 1);
    for c in 0..3 {
        let bright = percentile(&hist[c], count - 1 - count / 96).saturating_sub(high[c]);
        let dark = low[c].saturating_sub(percentile(&hist[c], count / 96));
        if bright > best {
            (best, channel, base, sign) = (bright, c, high[c], 1);
        }
        if dark > best {
            (best, channel, base, sign) = (dark, c, low[c], -1);
        }
    }
    if best < 48 {
        return None;
    }
    let map: [u8; 256] = std::array::from_fn(|i| {
        (sign * (i as i32 - base as i32) * 255 / (best as i32)).clamp(0, 255) as u8
    });
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for p in row(frame, y) {
            // Do not introduce opaque ink from hidden source RGB.
            if p[3] < 250 {
                return None;
            }
            let v = map[p[channel] as usize];
            out.extend_from_slice(&[v, v, v, 255]);
        }
    }
    Some(out)
}

// Estimate the usable range, including alpha for transparent labels. The
// robust median supplies the exposed background when a row is deskewed.
fn tone(frame: Frame<'_>) -> (u8, Pixel) {
    let mut hist = [[0u32; 256]; 4];
    let step = (frame.bounds().area() as usize / 8192) | 1;
    let mut n = 0;
    for y in 0..frame.height as usize {
        for p in row(frame, y).iter().skip(y % step).step_by(step) {
            for c in 0..4 {
                hist[c][usize::from(if p[3] == 0 { 0 } else { p[c] })] += 1;
            }
            n += 1;
        }
    }
    let range = hist
        .iter()
        .map(|b| percentile(b, n - 1 - n / 64) - percentile(b, n / 64))
        .max()
        .unwrap_or(0);
    (range, std::array::from_fn(|c| percentile(&hist[c], n / 2)))
}

struct Edge {
    x: u16,
    y: u16,
    weight: u8,
}

struct Evidence {
    points: Vec<Edge>,
    range: u32,
    bg: Pixel,
}

fn evidence(input: Frame<'_>) -> Option<Evidence> {
    let (range, bg) = tone(input);
    if range < 22 {
        return None;
    }
    let level = (range / 9).max(8);
    let mut points = Vec::new();
    let (mut h, mut v, mut peak) = (0u32, 0u32, 0u32);
    // Enlarging a label spreads each transition across multiple pixels.
    // Keep single-pixel edges for already sharp text, even in a tall crop.
    let smooth = input.height >= 80
        && (0..input.height as usize)
            .step_by(3)
            .flat_map(|y| row(input, y).windows(2).step_by(3))
            .filter(|pair| diff(pair[0], pair[1]) >= range / 3)
            .take(16)
            .count()
            < 16;
    let radius = if smooth {
        (input.height as usize / 40).clamp(1, 8)
    } else {
        1
    };
    for y in 0..input.height as usize {
        let line = row(input, y);
        let last = row(input, y.saturating_sub(radius));
        let mut tally = 0;
        for x in radius..line.len() {
            let dx = diff(line[x - radius], line[x]);
            let dy = diff(last[x], line[x]);
            if dx >= level {
                tally += dx as u32;
                points.push(Edge {
                    x: (x - radius / 2) as u16,
                    y: y as u16,
                    weight: dx,
                });
            }
            if dy >= level {
                v += dy as u32;
            }
        }
        h += tally;
        peak = peak.max(tally);
    }
    // Require repeated strokes, with some structure along both axes. Single
    // borders, slowly changing gradients and small bits of art lack that support.
    let range = u32::from(range);
    if points.len() < 15
        || 2 * h < range * input.height
        || 3 * peak < 4 * range
        || 4 * v < h
        || v > h * 4
    {
        return None;
    }
    Some(Evidence { points, range, bg })
}

// A drift of d pixels across the strip maps its left and right ends to
// offsets max(0,d) and max(0,-d). Retain the whole image through the shear.
fn offset(x: usize, w: usize, d: i32) -> usize {
    let col = if d >= 0 { w - 1 - x } else { x };
    (d.unsigned_abs() as usize * col * 256) / (w - 1)
}

// Project horizontal stroke transitions at subpixel row positions. With
// width <= 4096 the total weight per projected row fits comfortably in u32.
fn trace(edges: &[Edge], w: usize, h: usize, d: i32, step: usize) -> Vec<u32> {
    let mut hist = vec![0; h + d.unsigned_abs() as usize + 1];
    for p in edges.iter().step_by(step) {
        let y = offset(p.x as usize, w, d) + (p.y as usize) * 256;
        let f = (y & 255) as u32;
        let a = p.weight as u32;
        hist[y >> 8] += a * (256 - f);
        hist[(y >> 8) + 1] += a * f;
    }
    hist
}

// A common baseline concentrates the evidence into fewer rows. Probe on a
// bounded sample, refine near the maximum, and leave nearly flat strips alone.
fn drift(points: &[Edge], w: usize, h: usize) -> i32 {
    if w < 40 || (w <= h && h < 50) {
        return 0;
    }
    let cap = (h * 4 / 5).min(w / 4) as i32;
    let step = (cap / 20).max(1);
    let score = |d: i32| {
        let probe = trace(points, w, h, d, points.len().div_ceil(3072));
        probe
            .windows(2)
            .map(|p| u64::from((p[0] + p[1]) >> 8).pow(2))
            .sum::<u64>()
    };
    let flat = score(0);
    let (mut best, mut top) = (0, flat);
    for sign in [-1, 1] {
        for i in (step..=cap).step_by(step as usize) {
            let s = score(i * sign);
            if s > top {
                (best, top) = (i * sign, s);
            }
        }
    }
    let center = best;
    if step > 1 {
        for d in (center - step + 1).max(-cap)..=(center + step - 1).min(cap) {
            let s = score(d);
            if s > top {
                (best, top) = (d, s);
            }
        }
    }
    if best.abs() >= 2 && top > flat + flat / 25 {
        best
    } else {
        0
    }
}

fn bands(p: &[u32], width: u32, range: u32) -> Option<Vec<Rect>> {
    let n = p.len() - 1;
    let peak = *p.iter().max()?;
    let quiet = (range * 90).max(peak / 60);
    let mut runs = Vec::<(usize, usize)>::new();
    for (i, &v) in p[..n].iter().enumerate() {
        if v < quiet {
            continue;
        }
        if let Some((_, end)) = runs.last_mut()
            && i <= *end + 1
        {
            *end = i + 1;
        } else {
            runs.push((i, i + 1));
        }
    }
    // Merge detached accents and underdots into the nearest strong band.
    // A small but isolated second line is still a separate reading.
    let biggest = runs.iter().map(|&(i, j)| j - i).max()?;
    let mass = |a: usize, b: usize| p[a..b].iter().map(|&v| v as u64).sum::<u64>();
    let total = mass(0, n);
    let mut i = 0;
    while i < runs.len() && runs.len() > 1 {
        let (a, b) = runs[i];
        let prev = if i > 0 { a - runs[i - 1].1 } else { usize::MAX };
        let next = if i + 1 < runs.len() {
            runs[i + 1].0 - b
        } else {
            usize::MAX
        };
        let near = prev.min(next) <= (biggest / 3).max(3);
        if (b - a) * 10 >= biggest * 6
            || ((b - a) * 4 >= biggest && b - a >= 5 && (!near || mass(a, b) * 12 >= total))
        {
            i += 1;
            continue;
        }
        if near {
            if prev < next {
                runs[i - 1].1 = b;
            } else {
                runs[i + 1].0 = a;
            }
        }
        runs.remove(i);
    }
    if biggest < 5 || runs.is_empty() || runs.len() > 4 {
        return None;
    }
    let mut out = Vec::new();
    for (i, &(top, bottom)) in runs.iter().enumerate() {
        let h = bottom - top;
        if h < 5 || h * 4 < biggest || h > 2 * width as usize {
            return None;
        }
        let low = if i == 0 { 0 } else { (top + runs[i - 1].1) / 2 };
        let high = if i + 1 == runs.len() {
            n
        } else {
            (bottom + runs[i + 1].0) / 2
        };
        let a = top.saturating_sub(2).max(low);
        let b = (bottom + 2).min(high);
        out.push(Rect::new(0, a as u32, width, (b - a) as u32));
    }
    Some(out)
}

fn shear(frame: Frame<'_>, d: i32, bg: Pixel) -> Vec<u8> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let offsets: Vec<_> = (0..w).map(|x| offset(x, w, d)).collect();
    let mut raster = vec![0; 4 * w * (h + d.unsigned_abs() as usize)];
    for (y, dst) in raster.chunks_exact_mut(w * 4).enumerate() {
        for (x, p) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let q = (y + 1) * 256;
            let source = |i: usize| if i < h { row(frame, i)[x] } else { bg };
            if q < offsets[x] {
                *p = bg;
                continue;
            }
            let n = q - offsets[x];
            let j = n >> 8;
            let f = n & 255;
            let a = if j == 0 { bg } else { source(j - 1) };
            let b = source(j);
            if a[3] == b[3] {
                *p = std::array::from_fn(|c| {
                    ((a[c] as usize * (256 - f) + b[c] as usize * f + 128) >> 8) as u8
                });
            } else {
                // The input uses straight alpha. Interpolate premultiplied
                // colors so transparent margins do not tint the first stroke.
                let lo = a[3] as usize * (256 - f);
                let hi = b[3] as usize * f;
                let alpha = lo + hi;
                p[3] = ((alpha + 128) >> 8) as u8;
                for c in 0..3 {
                    let sum = a[c] as usize * lo + b[c] as usize * hi + alpha / 2;
                    p[c] = sum.checked_div(alpha).unwrap_or_default() as u8;
                }
            }
        }
    }
    raster
}

// Restore the axis-aligned envelope of a line or word in crop coordinates.
// Translation to a --region origin happens once, in the caller.
fn original(rect: &mut Rect, w: usize, h: usize, d: i32) {
    let a = offset((rect.x as usize).min(w - 1), w, d);
    let b = offset((rect.right().saturating_sub(1) as usize).min(w - 1), w, d);
    let top = (rect.y as usize)
        .saturating_sub(a.max(b).div_ceil(256))
        .min(h - 1);
    let end = (rect.bottom() as usize)
        .saturating_sub(a.min(b) / 256)
        .clamp(top + 1, h);
    rect.y = top as u32;
    rect.height = (end - top) as u32;
}

// A short row next to a much longer one may inherit the width of the
// entire block. A document re-read can refine its words without revising
// that original envelope. Keep the union when the excess is substantial.
fn align_row(line: &mut Line) {
    if line.confidence < 0.90 || line.words.is_empty() {
        return;
    }
    let mut left = line.rect.right();
    let mut right = line.rect.x;
    let mut top = line.rect.bottom();
    let mut bottom = line.rect.y;
    for word in &line.words {
        let r = word.rect;
        if r.is_empty() || r.intersection(line.rect) != Some(r) {
            return;
        }
        left = left.min(r.x);
        right = right.max(r.right());
        top = top.min(r.y);
        bottom = bottom.max(r.bottom());
    }
    if line.rect.width >= right - left + line.rect.height {
        line.rect = Rect::new(left, top, right - left, bottom - top);
    }
}

pub(crate) fn read(
    engine: &Engine,
    frame: Frame<'_>,
    options: Options,
) -> Result<Option<Read>, String> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    if !(5..=320).contains(&h) || !(6..=4096).contains(&w) {
        return Ok(None);
    }
    let start = Instant::now();
    let adjusted = foreground(frame);
    let frame = if let Some(bytes) = &adjusted {
        Frame::new(bytes, frame.width, frame.height, w * 4)?
    } else {
        frame
    };
    let Some(e) = evidence(frame) else {
        return Ok(None);
    };
    let d = drift(&e.points, w, h);
    let trace = trace(&e.points, w, h, d, 1);
    let Some(boxes) = bands(&trace, frame.width, e.range) else {
        return Ok(None);
    };
    drop(e.points);
    let raster;
    let view = if d != 0 {
        raster = shear(frame, d, e.bg);
        Frame::new(&raster, frame.width, frame.height + d.unsigned_abs(), w * 4)?
    } else {
        frame
    };
    let detected = start.elapsed().as_micros() as u64;
    let (mut lines, mut profile) = engine.document_regions_profile(view, &boxes, options)?;
    if d != 0 {
        for line in &mut lines {
            original(&mut line.rect, w, h, d);
            for word in &mut line.words {
                original(&mut word.rect, w, h, d);
            }
        }
    }
    // A picture can trip the edge detector. Require at least one credible
    // transcription whose width can be explained by its glyphs. A single
    // symbol is allowed when the whole input was one compact mark.
    let credible = |line: &Line| {
        let n = line.text.chars().count() as u32;
        let wide = line.rect.width > 2 * line.rect.height;
        let threshold = if n <= 2 && wide { 0.95 } else { 0.90 };
        line.confidence >= threshold
            && line.rect.width <= line.rect.height * 2 * n
            && (line.text.chars().any(char::is_alphanumeric) || (boxes.len() == 1 && !wide))
    };
    if !options.literal && !lines.iter().any(credible) {
        profile.rejected += lines.len();
        lines.clear();
    }
    if boxes.len() > 1 && !options.literal {
        for line in &mut lines {
            align_row(line);
        }
    }
    profile.detect_us += detected;
    profile.total_us = start.elapsed().as_micros() as u64;
    let route = if boxes.len() == 1 {
        "crop-line"
    } else {
        "crop-rows"
    };
    Ok(Some(Read {
        route,
        straightened: d != 0,
        lines,
        profile,
    }))
}
