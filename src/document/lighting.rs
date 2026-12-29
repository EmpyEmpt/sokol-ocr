//! Normalize the slow changes in reflected light across a photographed page.
//! Estimate the paper color from coarse tiles, then interpolate the background
//! at each pixel. This keeps fine strokes gray instead of binarizing the page.

fn paper_grid<const STEP: usize, const BINS: usize>(
    pixels: &[u8],
    width: usize,
    flip: u8,
) -> Vec<i32> {
    let height = pixels.len() / 4 / width;
    let mut grid = Vec::with_capacity(width.div_ceil(STEP) * height.div_ceil(STEP));
    for top in (0..height).step_by(STEP) {
        for left in (0..width).step_by(STEP) {
            let mut hist = [0u8; BINS];
            let quantum = (256 / BINS) as u8;
            let mut n = 0;
            for y in (top..height.min(top + STEP)).step_by(STEP / 8) {
                for x in (left..width.min(left + STEP)).step_by(STEP / 8) {
                    let g = pixels[4 * (y * width + x) + 1] ^ flip;
                    hist[(g / quantum) as usize] += 1;
                    n += 1;
                }
            }
            // The 80th percentile suppresses isolated reflections and ink.
            let mut sum = 0u32;
            for (i, &v) in hist.iter().enumerate().rev() {
                sum += u32::from(v);
                if sum * 5 >= n {
                    grid.push(quantum as i32 * i as i32 + quantum as i32 / 2);
                    break;
                }
            }
        }
    }
    grid
}

pub(super) fn level(pixels: &mut [u8], width: usize) {
    normalize::<32, 64>(pixels, width, 5);
}

fn normalize<const STEP: usize, const BINS: usize>(pixels: &mut [u8], width: usize, gain: i16) {
    let mut dark_count = 0;
    let mut total = 0;
    for p in pixels.as_chunks::<4>().0.iter().step_by(59) {
        dark_count += usize::from(p[1] < 128);
        total += 1;
    }
    let dark = dark_count * 2 > total;
    let grid = paper_grid::<STEP, BINS>(pixels, width, if dark { 255 } else { 0 });
    let count = width.div_ceil(STEP);
    let mut row = vec![0i32; count + 1];
    let mut bias = vec![0i16; width];
    for (i, line) in pixels.chunks_exact_mut(4 * width).enumerate() {
        let y = i.saturating_sub(STEP / 2);
        let f = (y % STEP) as i32;
        let base = (y / STEP) * count;
        let next = (base + count).min(grid.len() - count);
        for x in 0..count {
            row[x] = (grid[base + x] * (STEP as i32 - f) + grid[next + x] * f + STEP as i32 / 2)
                / STEP as i32;
        }
        row[count] = row[count - 1];
        for (j, b) in bias.iter_mut().enumerate() {
            let x = j.saturating_sub(STEP / 2);
            let left = row[x / STEP];
            let right = row[x / STEP + 1];
            let paper = (left
                + ((right - left) * (x % STEP) as i32 + STEP as i32 / 2) / STEP as i32)
                as i16;
            // Expand contrast around the local paper color and discard the
            // first five gray levels of camera noise. Gain is in quarter units.
            *b = if dark {
                -gain * (260 - paper)
            } else {
                4 * 255 + 3 - gain * (paper - 5)
            };
        }
        for (p, &b) in line.as_chunks_mut::<4>().0.iter_mut().zip(&bias) {
            for c in &mut p[..3] {
                *c = ((gain * i16::from(*c) + b) >> 2).clamp(0, 255) as u8;
            }
        }
    }
}

// A faint line contains both strokes and narrow gaps between strokes.
// Noise tends to have equal numbers of both polarities. Rules and graph
// paper produce long runs of a single orientation or very few gaps.
fn strokes(frame: crate::Frame<'_>, flip: u8) -> bool {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let inset_x = (width / 16).max(4);
    let inset_y = (height / 16).max(4);
    let p = frame.pixels;
    let stride = frame.stride;
    let mut support = [0u32; 2];
    let mut gaps = 0;
    let mut stems = 0;
    let mut edges = 0;
    for y in (inset_y..height - inset_y).step_by(7) {
        for x in (inset_x..width - inset_x).step_by(11) {
            let at = y * stride + 4 * x + 1;
            let sample = |i: usize| i16::from(p[i] ^ flip);
            let center = sample(at);
            let mut edge = false;
            for (n, delta, along) in [(0, 12, stride), (1, 3 * stride, 4)] {
                let a = sample(at - delta) - center;
                let b = sample(at + delta) - center;
                edge |= b.abs() >= 13;
                let ink = a.min(b) >= 10;
                if !ink && a.max(b) > -10 {
                    continue;
                }
                stems += u32::from(ink);
                // Require a second point one pixel along the stroke.
                if [at - along, at + along].iter().any(|&i| {
                    let c = sample(i);
                    let a = sample(i - delta) - c;
                    let b = sample(i + delta) - c;
                    if ink { a.min(b) >= 8 } else { a.max(b) <= -8 }
                }) {
                    support[n] += u32::from(ink);
                    gaps += u32::from(!ink);
                }
            }
            edges += u32::from(edge);
        }
    }
    // Demand a clear majority of persistent strokes on the sampled
    // dark or light side, with a usable sample along each axis.
    let paired = support[0] + support[1];
    paired >= 32
        && support[0].min(support[1]) * 16 >= edges
        && paired * 5 >= 3 * stems
        && paired * 4 >= 5 * gaps
        && paired <= 4 * gaps
}

// Faint scans have many small, organized edges but few strong transitions.
// Their absolute brightness varies too much for a global contrast stretch.
pub(super) fn faded(frame: crate::Frame<'_>) -> Option<Vec<u8>> {
    if frame.width < 320 || frame.height < 200 || frame.bounds().area() > 4 * 1024 * 1024 {
        return None;
    }
    let mut total = 0u32;
    let mut dark = 0;
    let mut strong = 0;
    let mut edges = 0;
    let mut sum = 0.;
    let mut energy = 0.;
    let mut rows = 0.;
    let mut hist = [0u32; 256];
    for y in (0..frame.height as usize - 3).step_by(7) {
        let p = y * frame.stride + 1;
        let mut count = 0;
        for x in (0..frame.width as usize - 3).step_by(11) {
            let i = p + 4 * x;
            let value = frame.pixels[i];
            dark += u32::from(value < 128);
            let diff = value
                .abs_diff(frame.pixels[i + 12])
                .max(value.abs_diff(frame.pixels[i + 3 * frame.stride]));
            hist[diff as usize] += 1;
            total += 1;
            edges += u32::from(diff >= 13);
            strong += u32::from(diff >= 64);
            count += u32::from(diff >= 17);
        }
        let n = count as f64;
        sum += n;
        energy += n * n;
        rows += 1.;
        // An ordinary page already shows strong edges in the first quarter.
        if strong >= 48
            && strong * 6 > edges
            && total * 4 >= frame.bounds().area() as u32 / (7 * 11)
        {
            return None;
        }
    }
    // Uniform noise lacks quiet interline bands, so require a nontrivial
    // coefficient of variation across the row-wise edge counts.
    if edges * 50 < total
        || edges * 2 > total
        || strong * 12 >= edges
        || energy * rows < 1.10 * sum * sum
    {
        return None;
    }
    let mut cumulative = 0;
    let mut peak = 0;
    for (i, &n) in hist.iter().enumerate().rev() {
        cumulative += n;
        if cumulative * 200 >= total {
            peak = i;
            break;
        }
    }
    if !(20..=72).contains(&peak) || !strokes(frame, if 2 * dark > total { 255 } else { 0 }) {
        return None;
    }
    // Bring a high percentile edge to about 190 levels, limiting gain to 6x.
    let gain = (4 * 190 / peak as i16).clamp(10, 24);
    let mut pixels = Vec::with_capacity(frame.width as usize * frame.height as usize * 4);
    for y in 0..frame.height as usize {
        let start = y * frame.stride;
        pixels.extend_from_slice(&frame.pixels[start..start + frame.width as usize * 4]);
    }
    normalize::<16, 256>(&mut pixels, frame.width as usize, gain);
    Some(pixels)
}

// A faint exposure seldom retains fully dark stems. When the source is
// small, sample the line image at half-pixel intervals before detection.
pub(super) fn expand(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * 16];
    for y in 0..2 * h {
        let row = (y / 2) * w;
        let other = if y % 2 == 0 {
            row.saturating_sub(w)
        } else {
            (row + w).min((h - 1) * w)
        };
        let line = &mut out[y * w * 8..(y + 1) * w * 8];
        for (x, q) in line.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let col = x / 2;
            let x2 = if x % 2 == 0 {
                col.saturating_sub(1)
            } else {
                (col + 1).min(w - 1)
            };
            for (c, v) in q.iter_mut().enumerate() {
                let read = |r, x| u16::from(pixels[(r + x) * 4 + c]);
                *v = ((9 * read(row, col)
                    + 3 * read(row, x2)
                    + 3 * read(other, col)
                    + read(other, x2)
                    + 8)
                    / 16) as u8;
            }
        }
    }
    out
}
