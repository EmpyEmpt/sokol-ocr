use super::{Canvas, Detection};
use crate::engine::MAX_LINES;

const CORE: f32 = -0.2006707; // logit(0.45)
const STRIDE: f32 = 4.;
const DISTANCE: f32 = 16.;

fn median(values: &mut [f32]) -> f32 {
    let n = values.len();
    let (left, mid, _) = values.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n.is_multiple_of(2) {
        (*mid + left.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 0.5
    } else {
        *mid
    }
}

// Adjacent line cores can touch at reduced resolution. Only link cells
// whose predictions project to the same horizontal band.
fn same_band(y: usize, other: usize, i: usize, j: usize, top: &[f32], bottom: &[f32]) -> bool {
    let mid = |p: usize, r: usize| STRIDE * r as f32 + 0.5 * DISTANCE * (bottom[p] - top[p]);
    let h = |p: usize| DISTANCE * (bottom[p] + top[p]);
    (mid(i, y) - mid(j, other)).abs() <= 1.5 + 0.45 * h(i).min(h(j))
}

pub(super) fn lines(canvas: &Canvas, maps: &[f32]) -> Result<Vec<Detection>, String> {
    let n = canvas.side / 4;
    let (core, maps) = maps.split_at(n * n);
    let (full, distances) = maps.split_at(n * n);
    let (top, bottom) = distances.split_at(n * n);
    let mut active: Vec<u8> = core
        .iter()
        .enumerate()
        .map(|(i, &s)| u8::from(s >= CORE && top[i] + bottom[i] > 0.1))
        .collect();
    let mut queue = Vec::new();
    let mut upper = Vec::new();
    let mut lower = Vec::new();
    let mut result = Vec::new();
    for seed in 0..active.len() {
        if active[seed] == 0 {
            continue;
        }
        active[seed] = 0;
        queue.clear();
        queue.push(seed);
        upper.clear();
        lower.clear();
        let mut start = n;
        let mut end = 0;
        let mut score = 0.0;
        let mut cursor = 0;
        while cursor < queue.len() {
            let i = queue[cursor];
            cursor += 1;
            let (x, y) = (i % n, i / n);
            start = start.min(x);
            end = end.max(x + 1);
            let cy = STRIDE * (y as f32 + 0.5);
            upper.push(cy - DISTANCE * top[i]);
            lower.push(cy + DISTANCE * bottom[i]);
            score += 1. / (1. + (-core[i]).exp());
            for yy in y.saturating_sub(1)..=(y + 1).min(n - 1) {
                for xx in x.saturating_sub(2)..=(x + 2).min(n - 1) {
                    let j = yy * n + xx;
                    if active[j] == 0 {
                        continue;
                    }
                    // A missed cell is bridgeable along a line only with
                    // evidence in the second, full-height text map.
                    if x.abs_diff(xx) == 2 && (y != yy || full[(i + j) / 2] < 0.) {
                        continue;
                    }
                    if same_band(y, yy, i, j, top, bottom) {
                        active[j] = 0;
                        queue.push(j);
                    }
                }
            }
        }
        let confidence = score / queue.len() as f32;
        if queue.len() == 1 && confidence < 0.8 {
            continue;
        }
        let y0 = median(&mut upper);
        let y1 = median(&mut lower);
        let h = y1 - y0;
        if !(2.0..=canvas.side as f32).contains(&h) {
            continue;
        }
        let inset = (h * 0.10).min((end - start) as f32 * STRIDE * 0.095);
        let dx = inset + 0.75;
        let dy = h * 0.06 + 0.5;
        let Some(rect) = canvas.project(
            start as f32 * STRIDE - dx,
            y0 - dy,
            end as f32 * STRIDE + dx,
            y1 + dy,
        ) else {
            continue;
        };
        if rect.width >= 2 && rect.height >= 3 {
            result.push(Detection { rect, confidence });
            if result.len() > MAX_LINES {
                return Err("Excessive dense line count".into());
            }
        }
    }
    result.sort_unstable_by_key(|line| (line.rect.y, line.rect.x));
    Ok(result)
}
