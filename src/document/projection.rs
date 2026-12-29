//! Curled paper displaces all baselines at a given horizontal position.
//! Compare the vertical ink profiles of neighboring strips, then fit a
//! continuous slope path with one extra degree of freedom for perspective.

use crate::Frame;

// Search vertical shifts per horizontal pixel. The local baseline slope
// may vary by ±0.20 and the page-wide perspective term by ±0.1125.
const BANDS: usize = 8;
const SLOPE: i32 = 16;
const KEY: i32 = 9;
const UNIT: f32 = 0.0125;
const RADIUS: i32 = SLOPE + KEY;
const PATHS: usize = (2 * SLOPE + 1) as usize;
const SAMPLES: usize = (2 * RADIUS + 1) as usize;
type Table = [[f32; SAMPLES]; BANDS];

pub(super) struct Curve {
    points: Vec<f32>,
    step: f32,
    origin: f32,
    center: f32,
    key: f32,
    height: f32,
}

impl Curve {
    pub(super) fn at(&self, x: f32) -> (f32, f32) {
        let t = (x - self.origin) / self.step;
        let i = (t as usize).min(self.points.len() - 2);
        let y = self.points[i] + (self.points[i + 1] - self.points[i]) * (t - i as f32);
        let spread = (x - self.center) * self.key;
        (y - spread, 1. + 2. * spread / self.height)
    }
}

fn blur(signal: &[f32], radius: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(signal.len());
    let mut sum: f32 = signal[..radius].iter().sum();
    let scale = 1. / (2 * radius + 1) as f32;
    for i in 0..signal.len() {
        if i > radius {
            sum -= signal[i - radius - 1]
        }
        if i + radius < signal.len() {
            sum += signal[i + radius];
        }
        out.push(sum * scale);
    }
    out
}

// Darkness relative to the brightest green-channel sample rejects gradual
// shading. The band pass preserves baselines across many writing systems.
fn profiles(frame: Frame<'_>, count: usize, step: usize, stride: usize) -> Vec<Vec<f32>> {
    let n = frame.height as usize / stride;
    let left = (frame.width as usize - count * step) / 2;
    let mut out = vec![vec![0.; n]; count];
    let rowbytes = count * step * 4;
    for y in 0..n {
        let start = (y * stride + stride / 2) * frame.stride + left * 4 + 1;
        let line = &frame.pixels[start..start + rowbytes - 1];
        for (i, column) in out.iter_mut().enumerate() {
            let from = i * step * 4;
            let block = &line[from..from + step * 4 - 1];
            let mut max = 0;
            let mut sum = 0u32;
            for x in (0..step).step_by(stride) {
                let v = block[4 * x];
                max = max.max(v);
                sum += u32::from(v);
            }
            column[y] =
                (max as f32 - sum as f32 / step.div_ceil(stride) as f32 - 8.).clamp(0., 96.);
        }
    }
    let small = ((step / stride + 7) / 16).clamp(1, 5);
    for column in &mut out {
        let low = blur(column, small * 7);
        let high = blur(&blur(column, small), small);
        for i in 0..n {
            column[i] = high[i] - low[i];
        }
    }
    out
}

fn correlate(a: &[f32], b: &[f32]) -> f32 {
    let mut aa = 0.;
    let mut bb = 0.;
    let mut ab = 0.;
    for (&x, &y) in a.iter().zip(b) {
        aa += x * x;
        bb += y * y;
        ab += x * y;
    }
    (2. * ab / (aa + bb + 100. * a.len() as f32)).clamp(-0.2, 1.0)
}

fn accumulate(table: &mut Table, a: &[f32], b: &[f32], scale: f32, weight: f32) {
    let reach = (scale * RADIUS as f32).ceil() as usize + 1;
    let n = a.len();
    let mut points = vec![0.; 2 * reach + 1];
    for (band, values) in table.iter_mut().enumerate() {
        let start = band * n / BANDS;
        let end = (band + 1) * n / BANDS;
        for (k, v) in points.iter_mut().enumerate() {
            let i = reach.saturating_sub(k);
            let j = k.saturating_sub(reach);
            let s = start.max(i);
            let e = end.min(n.saturating_sub(j));
            if e > s + 4 {
                *v = correlate(&a[s..e], &b[s - i + j..e - i + j]);
            } else {
                *v = 0.;
            }
        }
        for (s, target) in values.iter_mut().enumerate() {
            let x = (s as f32 - RADIUS as f32) * scale + reach as f32;
            let j = x as usize;
            *target += weight * (points[j] + (points[j + 1] - points[j]) * (x - j as f32));
        }
    }
}

// Maximize agreement over adjacent strips and longer pairs at each x.
// A single linear change in slope across y models converging baselines.
// Penalize large jumps in slope, while allowing local curvature at a fold.
fn solve(costs: &[Table]) -> Option<(Vec<f32>, f32)> {
    let mut best = 0.;
    let mut path = vec![0.; costs.len()];
    let mut key = 0.;
    let mut back = vec![[0u8; PATHS]; costs.len()];
    for k in -KEY..=KEY {
        let mut last = [0.; PATHS];
        let offsets: [usize; BANDS] = std::array::from_fn(|b| {
            (KEY as f32 + k as f32 * ((2 * b + 1) as f32 / BANDS as f32 - 1.)).round() as usize
        });
        for (i, table) in costs.iter().enumerate() {
            let mut next = [0.; PATHS];
            for (s, slot) in next.iter_mut().enumerate() {
                let mut score = 0.;
                for band in 0..BANDS {
                    score += table[band][s + offsets[band]] - table[band][RADIUS as usize];
                }
                score -= 0.014 * (s as i32 - SLOPE).abs() as f32 + 0.036 * k.abs() as f32;
                let mut max = last[s];
                let mut take = s;
                let start = s.saturating_sub(6);
                for (j, &prior) in last.iter().enumerate().take(s + 7).skip(start) {
                    let d = s.abs_diff(j) as f32;
                    let value = prior - 0.09 * d * d;
                    if value > max {
                        max = value;
                        take = j;
                    }
                }
                *slot = score + max;
                back[i][s] = take as u8;
            }
            last = next;
        }
        let (mut arg, &value) = last.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
        if value > best {
            best = value;
            key = k as f32 * UNIT;
            for i in (0..path.len()).rev() {
                path[i] = (arg as i32 - SLOPE) as f32 * UNIT;
                arg = back[i][arg] as usize;
            }
        }
    }
    // Require a material gain over the unmodified horizontal layout.
    (best > 0.12 * costs.len() as f32).then_some((path, key))
}

pub(super) fn estimate(frame: Frame<'_>) -> Option<Curve> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if w < 240 || h < 160 || w * h > 12 * 1024 * 1024 || w > 4 * h {
        return None;
    }
    let count = (w / 20).clamp(12, 40);
    let step = w / count;
    let stride = w.max(h).div_ceil(1250);
    let profiles = profiles(frame, count, step, stride);
    let pitch = step as f32 / stride as f32;
    let (flat, best, slope) = parallel(&profiles, pitch);
    // Keep an ordinary horizontal page untouched. Independent columns can
    // be vertically offset, so broad agreement alone does not justify a warp.
    let center = w as f32 * 0.5;
    if flat >= 0.18 && best - flat < 0.045 {
        return None;
    }
    if best >= 0.24 && best - flat >= 0.045 && coherent(&profiles, slope * pitch) {
        return Some(Curve {
            points: vec![-center * slope, center * slope],
            origin: 0.,
            step: w as f32,
            center,
            key: 0.,
            height: h as f32,
        });
    }
    let mut costs = vec![[[0.; SAMPLES]; BANDS]; count - 1];
    for (i, table) in costs.iter_mut().enumerate() {
        for (left, right, weight) in [(0, 1, 1.), (1, 2, 0.65)] {
            if i >= left && i + right < count {
                let scale = step as f32 * UNIT * (left + right) as f32 / stride as f32;
                accumulate(
                    table,
                    &profiles[i - left],
                    &profiles[i + right],
                    scale,
                    weight,
                );
            }
        }
    }
    let (slopes, key) = solve(&costs)?;
    let mut points = Vec::with_capacity(count);
    let mut sum = 0.;
    points.push(sum);
    for s in slopes {
        sum += s * step as f32;
        points.push(sum);
    }
    let offset = sum / 2.;
    for y in &mut points {
        *y -= offset;
    }
    Some(Curve {
        points,
        origin: ((w - count * step) / 2) as f32 + step as f32 * 0.5,
        step: step as f32,
        center: w as f32 * 0.5,
        key,
        height: h as f32,
    })
}

// A tilted scan has a stronger vertical projection at the same slope
// across most of the page. A coarse search followed by local refinement
// also resolves rolls too small for individual strip pairs to measure.
fn parallel(profiles: &[Vec<f32>], step: f32) -> (f32, f32, f32) {
    let n = profiles.len() as f32;
    let h = profiles[0].len();
    let mut norm = 1f32;
    for column in profiles {
        norm += column.iter().map(|&v| v * v).sum::<f32>();
    }
    let mut aligned = vec![0f32; h];
    let mut evaluate = |s: f32| {
        aligned.fill(0.);
        for (i, column) in profiles.iter().enumerate() {
            let d = (s * step * (i as f32 + 0.5 - n * 0.5)).round() as i32;
            let x = (-d).max(0) as usize;
            let y = d.max(0) as usize;
            if x.max(y) >= h {
                continue;
            }
            for (p, &v) in aligned[x..].iter_mut().zip(&column[y..]) {
                *p += v;
            }
        }
        let mut sums = [0f32; 8];
        for block in aligned.as_chunks::<8>().0 {
            for j in 0..8 {
                sums[j] += block[j] * block[j];
            }
        }
        sums.iter().sum::<f32>() / (n * norm)
    };
    let flat = evaluate(0.);
    let mut best = flat;
    let mut slope = 0.;
    let spacing = (3.5 / (step * n)).clamp(0.003, 0.008);
    let extent = (0.10 / spacing).round() as i32;
    for i in -extent..=extent {
        let s = i as f32 * spacing;
        let v = evaluate(s);
        if v > best {
            best = v;
            slope = s;
        }
    }
    let coarse = slope;
    for i in -6..=6 {
        let s = coarse + i as f32 * spacing / 6.;
        let v = evaluate(s);
        if v > best {
            best = v;
            slope = s;
        }
    }
    (flat, best, slope)
}

fn coherent(profiles: &[Vec<f32>], slope: f32) -> bool {
    let mut support = 0;
    for group in profiles.chunks(profiles.len().div_ceil(4)) {
        let mut delta = 0.;
        let mut total = 0.;
        for distance in [3usize, 5] {
            let shift = (distance as f32 * slope).round() as i32;
            if shift == 0 {
                continue;
            }
            let i = (-shift).max(0) as usize;
            let j = shift.max(0) as usize;
            for (a, b) in group.iter().zip(group.iter().skip(distance)) {
                if i >= a.len() || j >= a.len() {
                    continue;
                }
                let before = correlate(a, b);
                let after = correlate(&a[i..], &b[j..]);
                delta += after - before;
                total += 1.;
            }
        }
        if delta > total * 0.002 {
            support += 1;
        }
    }
    support >= 3
}
