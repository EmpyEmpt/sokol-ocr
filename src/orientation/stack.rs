//! Reassemble upright letters that follow a diagonal or vertical path.
use super::{
    geometry::{Axis, union},
    ink::Ink,
    patch::{Patch, Projection, prepare},
};
use crate::{Frame, Rect};

pub(super) const MAX_AREA: u64 = 512 * 1024;

// A staircase of upright glyphs has breaks along the screen's x or y
// axis even when its fitted baseline runs through every letter.
pub(super) fn segment(mask: &[u8], bounds: Rect, vertical: bool, level: u8) -> Vec<Rect> {
    let w = bounds.width;
    let h = bounds.height;
    let (u, v) = if vertical { (h, w) } else { (w, h) };
    let mut boxes = Vec::<Rect>::new();
    let mut blank = true;
    for i in 0..u {
        let mut top = v;
        let mut bottom = 0;
        for j in 0..v {
            let k = if vertical { i * w + j } else { j * w + i };
            if mask[k as usize] >= level {
                top = top.min(j);
                bottom = j + 1;
            }
        }
        if top >= bottom {
            blank = true;
            continue;
        }
        let r = if vertical {
            Rect::new(top, i, bottom - top, 1)
        } else {
            Rect::new(i, top, 1, bottom - top)
        };
        if !blank && let Some(last) = boxes.last_mut() {
            *last = union(*last, r);
        } else {
            boxes.push(r);
        }
        blank = false;
    }
    boxes
}

fn median(mut values: Vec<u32>) -> u32 {
    let mid = values.len() / 2;
    *values.select_nth_unstable(mid).1
}

// Two characters rarely define a reliable baseline. Consider such a
// short stack only for similarly sized, approximately square glyphs.
// Recognition must then confirm the expected script and length.
fn square_pair(boxes: &[Rect], vertical: bool) -> bool {
    let a = boxes[0];
    let b = boxes[1];
    let size = a.height.max(b.height);
    if size < 9
        || a.height.min(b.height) * 3 < 2 * size
        || [a, b]
            .iter()
            .any(|r| r.width * 2 < size || r.width * 2 > 3 * size)
    {
        return false;
    }
    if vertical {
        let middle = |r: Rect| r.x + r.width / 2;
        middle(a).abs_diff(middle(b)) * 4 <= size && b.y - a.bottom() < size * 2
    } else {
        let step = (a.y + a.height / 2).abs_diff(b.y + b.height / 2);
        b.x - a.right() <= size / 2 && step * 5 >= size && step < size
    }
}

fn letters(mask: &[u8], bounds: Rect, vertical: bool, peak: u8) -> Option<(Vec<Rect>, u32)> {
    let mut boxes = segment(
        mask,
        bounds,
        vertical,
        (peak / 2).min(*mask.iter().max()? / 2),
    );
    if !(2..=48).contains(&boxes.len()) {
        return None;
    }
    let x_height = |boxes: &[Rect], divisor: usize| {
        let mut heights = boxes.iter().map(|r| r.height).collect::<Vec<_>>();
        let i = heights.len() / divisor;
        *heights.select_nth_unstable(i).1
    };
    // Upright text may initially include isolated dots and accents, so
    // use the median until they have been reunited with their base glyphs.
    let q1 = x_height(&boxes, 4);
    let median = if vertical { x_height(&boxes, 2) } else { q1 };
    let has_marks = q1 * 2 < median;
    let size = if has_marks { median } else { q1 };
    if !(5..=144).contains(&size) {
        return None;
    }
    // A disconnected accent or stem can create a second slice of the
    // same letter. Rejoin it before estimating the step between letters.
    let mut i = 1;
    while i < boxes.len() {
        let a = boxes[i - 1];
        let b = boxes[i];
        let join = if vertical {
            a.height.min(b.height) * 2 < size && b.y - a.bottom() < size / 2
        } else {
            a.bottom().abs_diff(b.bottom()) <= size / 10
                && a.y.abs_diff(b.y) <= size / 10
                && b.x - a.right() <= size / 4
                && a.width.min(b.width) * 2 <= size
        };
        if join {
            boxes[i - 1] = union(a, b);
            boxes.remove(i);
        } else {
            i += 1;
        }
    }
    let size = if has_marks { x_height(&boxes, 4) } else { size };
    if boxes.len() == 2 && !square_pair(&boxes, vertical) {
        return None;
    }
    if boxes.len() < 2
        || !(5..=144).contains(&size)
        || boxes
            .iter()
            .any(|r| r.height * 2 < size || r.width > 3 * size || r.height * 2 > 5 * size)
    {
        return None;
    }
    Some((boxes, size))
}

fn baselines(
    mask: &[u8],
    bounds: Rect,
    boxes: &[Rect],
    size: u32,
    gaps: &[u32],
    gap_limit: u32,
) -> Option<Vec<i32>> {
    let mut pos = vec![0];
    for &d in gaps {
        pos.push(pos.last().unwrap() + 1 + i32::from(d > gap_limit));
    }
    // Use the median slope of well separated pairs. Short pairs
    // are much more sensitive to descenders and varying letter heights.
    let mut rates = Vec::new();
    for i in 0..boxes.len() {
        for j in i + 1..boxes.len() {
            if j - i >= boxes.len() / 3 {
                rates.push(
                    (boxes[j].bottom() as i32 - boxes[i].bottom() as i32) as f32
                        / (pos[j] - pos[i]) as f32,
                );
            }
        }
    }
    rates.sort_unstable_by(f32::total_cmp);
    let rise = rates[rates.len() / 2];
    if rise.abs() < size as f32 * 0.18 {
        return None;
    }
    let natural_bottom =
        |i: usize| boxes[i].bottom() as i32 - (rise * pos[i] as f32).round() as i32;
    let mut bottoms = (0..boxes.len()).map(natural_bottom).collect::<Vec<_>>();
    bottoms.sort_unstable();
    let baseline = bottoms[bottoms.len() / 2];
    // Preserve descenders. A tall glyph with less ink below the x-height
    // than above it is more likely to have a tail than an ascender.
    let bottom = |i: usize| {
        let r = boxes[i];
        if r.height * 8 > 9 * size && i > 0 {
            let tail = r.height - size;
            let density = |y: u32| {
                (y..y + tail)
                    .map(|j| {
                        let k = (j * bounds.width + r.x) as usize;
                        mask[k..k + r.width as usize]
                            .iter()
                            .map(|&v| u32::from(v))
                            .sum::<u32>()
                    })
                    .sum::<u32>()
            };
            let top = density(r.y);
            let low = density(r.bottom() - tail);
            // A plain thin stem is not a descender just because antialiasing
            // made its last row slightly fainter than its first row.
            if low < top && (r.width * 2 >= size || low * 5 < top * 4) {
                return baseline + tail as i32;
            }
        }
        if natural_bottom(i).abs_diff(baseline) * 3 <= size {
            baseline
        } else {
            natural_bottom(i)
        }
    };
    Some((0..boxes.len()).map(bottom).collect())
}

pub(super) fn stacked(frame: Frame<'_>, bounds: Rect, axis: Axis, ink: &Ink) -> Option<Patch> {
    let vertical = axis.unit.0.abs() < 0.25;
    if axis.unit.1.abs() < 0.18
        || bounds.area() > MAX_AREA
        || (!vertical && axis.unit.0.abs() < 0.5)
    {
        return None;
    }
    let mask = ink.tile(frame, bounds);
    let (boxes, size) = letters(&mask, bounds, vertical, ink.peak)?;
    let gaps = boxes
        .windows(2)
        .map(|p| {
            if vertical {
                p[1].y - p[0].bottom()
            } else {
                p[1].x - p[0].right()
            }
        })
        .collect::<Vec<_>>();
    let gap_limit = (size * 2).div_ceil(5).max(median(gaps.clone()) * 2);
    let bottoms = baselines(&mask, bounds, &boxes, size, &gaps, gap_limit)?;
    let spacing = gaps
        .iter()
        .map(|&gap| {
            if gap > gap_limit {
                (size * 3 / 5).max(2)
            } else if vertical {
                (size / 7).max(1)
            } else {
                gap.min(size / 5).max(1)
            }
        })
        .collect::<Vec<_>>();
    assemble(&mask, bounds, &boxes, size, &spacing, &bottoms)
}

pub(super) fn assemble(
    mask: &[u8],
    bounds: Rect,
    boxes: &[Rect],
    size: u32,
    spacing: &[u32],
    bottoms: &[i32],
) -> Option<Patch> {
    let min_y = (0..boxes.len())
        .map(|i| bottoms[i] - boxes[i].height as i32)
        .min()?;
    let max_y = *bottoms.iter().max()?;
    let h = (max_y - min_y) as u32 + 4;
    if h * 2 > 5 * size + 8 {
        return None;
    }
    let mut x = 2;
    let mut tiles = Vec::new();
    for (i, &r) in boxes.iter().enumerate() {
        let y = (bottoms[i] - min_y) as u32 + 2 - r.height;
        if i > 0 {
            x += spacing[i - 1];
        }
        let dst = Rect::new(x, y, r.width, r.height);
        tiles.push((dst, r.translated(bounds.x, bounds.y)));
        x += r.width;
    }
    let w = x + 2;
    let mut data = vec![0u8; (w * h) as usize];
    // Include a one-pixel fringe so anti-aliased edges survive.
    for &(dst, src) in &tiles {
        for j in -1..=src.height as i32 {
            for i in -1..=src.width as i32 {
                let px = src.x as i32 + i;
                let py = src.y as i32 + j;
                if px < bounds.x as i32
                    || px >= bounds.right() as i32
                    || py < bounds.y as i32
                    || py >= bounds.bottom() as i32
                {
                    continue;
                }
                let from = ((py as u32 - bounds.y) * bounds.width + px as u32 - bounds.x) as usize;
                let to = ((dst.y as i32 + j) * w as i32 + dst.x as i32 + i) as usize;
                data[to] = mask[from].max(data[to]);
            }
        }
    }
    prepare(data, w, h, Projection::Stacked(tiles))
}

// A word space can split a staircase into two contour groups. Reunite
// them only when the translated glyphs have a consistent step, including
// the extra pitch at a space. Ordinary tilted words rarely have such a
// run of axis-aligned breaks.
pub(super) fn regular(map: &Projection, vertical: bool) -> bool {
    let Projection::Stacked(tiles) = map else {
        return false;
    };
    if tiles.len() < 4 {
        return false;
    }
    if vertical {
        // A horizontal caption between aligned columns can look like a
        // narrow extra step. Each tile must stay on the same centerline.
        let centers = tiles
            .iter()
            .map(|(_, r)| r.x + r.width / 2)
            .collect::<Vec<_>>();
        let x = median(centers.clone());
        let em = median(tiles.iter().map(|(_, r)| r.height).collect());
        if centers.iter().any(|&v| v.abs_diff(x) * 4 > em) {
            return false;
        }
    }
    let y = |r: Rect| (r.y + r.height / 2) as i32;
    let sign = (y(tiles.last().unwrap().1) - y(tiles[0].1)).signum();
    let mut deltas = Vec::new();
    for pair in tiles.windows(2) {
        let d = sign * (y(pair[1].1) - y(pair[0].1));
        if d < 1 {
            return false;
        }
        deltas.push(d as u32);
    }
    let pitch = median(deltas.clone());
    deltas
        .into_iter()
        .all(|d| d.abs_diff(pitch).min(d.abs_diff(2 * pitch)) * 2 <= pitch + 2)
}

pub(super) fn extensions(
    frame: Frame<'_>,
    groups: &[super::geometry::Group],
    axes: &[(Rect, Axis)],
    budget: &mut u64,
) -> Vec<(Rect, Axis, Patch)> {
    use super::geometry::Point;
    let mut out = Vec::new();
    if groups.len() > 512 || axes.len() > 128 {
        return out;
    }
    let mut allowance = (*budget).min(MAX_AREA);
    for &(r, axis) in axes {
        let vertical = axis.unit.0.abs() < 0.1;
        if !vertical && (axis.unit.1.abs() < 0.18 || axis.unit.0.abs() < 0.52) {
            continue;
        }
        let h = axis.height;
        for g in groups {
            let b = g.bounds;
            if b == r || b.height < 4 {
                continue;
            }
            let delta = Point::center(b) - axis.center;
            if vertical {
                let Some(gap) =
                    r.y.checked_sub(b.bottom())
                        .or_else(|| b.y.checked_sub(r.bottom()))
                else {
                    continue;
                };
                if gap as f32 > 4. * h || delta.0.abs() > 0.3 * h || b.width as f32 > 1.4 * h {
                    continue;
                }
            } else {
                let Some(gap) =
                    r.x.checked_sub(b.right())
                        .or_else(|| b.x.checked_sub(r.right()))
                else {
                    continue;
                };
                if gap as f32 > 1.4 * h
                    || delta.dot(axis.unit.normal()).abs()
                        > 0.68 * h + 0.05 * delta.dot(axis.unit).abs()
                {
                    continue;
                }
            }
            let clip = union(r, b);
            if clip.area() > allowance
                || clip.width.max(clip.height) > 2048
                || out.iter().any(|&(v, _, _)| v == clip)
            {
                continue;
            }
            let combined = Axis {
                center: Point::center(clip),
                width: clip.width as f32 * axis.unit.0.abs()
                    + clip.height as f32 * axis.unit.1.abs(),
                ..axis
            };
            let Some(ink) = Ink::new(frame, combined) else {
                continue;
            };
            allowance -= clip.area();
            *budget -= clip.area();
            if let Some(patch) = stacked(frame, clip, combined, &ink)
                && regular(&patch.map, vertical)
            {
                out.push((clip, combined, patch));
                if out.len() >= 16 {
                    return out;
                }
            }
        }
    }
    out
}

// A textured background can connect an isolated letter to nearby artwork.
// Continue a regular upright column by sampling the same centerline and
// pitch in source pixels, including where the next contour was discarded.
pub(super) fn continuation(
    frame: Frame<'_>,
    bounds: Rect,
    axis: Axis,
    map: &Projection,
    ink: &Ink,
    budget: &mut u64,
) -> Option<(Rect, Axis, Patch)> {
    use super::geometry::Point;
    let Projection::Stacked(tiles) = map else {
        return None;
    };
    if axis.unit.0.abs() > 0.05
        || !(3..=32).contains(&tiles.len())
        || !(6..=72).contains(&bounds.width)
        || bounds.height < bounds.width * 3
    {
        return None;
    }
    let cx = bounds.x + bounds.width / 2;
    let y = |r: Rect| r.y + r.height / 2;
    let first = tiles.first()?.1;
    let last = tiles.last()?.1;
    let size = median(tiles.iter().map(|(_, r)| r.height).collect());
    let pitch = median(tiles.windows(2).map(|p| y(p[1].1) - y(p[0].1)).collect());
    if pitch * 4 < 5 * size
        || pitch > 4 * size
        || !(9..=144).contains(&pitch)
        || tiles
            .iter()
            .any(|(_, r)| (r.x + r.width / 2).abs_diff(cx) * 4 > bounds.width)
        || tiles
            .windows(2)
            .any(|p| (y(p[1].1) - y(p[0].1)).abs_diff(pitch) * 3 > pitch)
    {
        return None;
    }
    let span = bounds.width * 3 / 4;
    let x = cx.checked_sub(span)?;
    if cx + span >= frame.width {
        return None;
    }
    let mut clip = bounds;
    for (edge, step) in [(first, -1i32), (last, 1i32)] {
        let mut center = y(edge);
        let mut previous = edge;
        for _ in 0..12 {
            let Some(next) = center.checked_add_signed(step * pitch as i32) else {
                break;
            };
            let Some(top) = next.checked_sub(pitch / 2) else {
                break;
            };
            if top + pitch >= frame.height {
                break;
            }
            let probe = Rect::new(x, top, span * 2, pitch);
            if probe.area() > *budget {
                return None;
            }
            *budget -= probe.area();
            let mask = ink.tile(frame, probe);
            let bands = segment(&mask, probe, true, ink.peak / 2);
            let Some(inked) = bands.into_iter().reduce(union) else {
                break;
            };
            let glyph = inked.translated(probe.x, probe.y);
            if glyph.width > bounds.width + 3
                || glyph.height * 2 < size
                || glyph.height * 4 > 7 * size
                || (glyph.x + glyph.width / 2).abs_diff(cx) * 4 > bounds.width
                || y(glyph).abs_diff(next) * 5 > pitch
                || glyph.y <= top
                || glyph.bottom() >= probe.bottom()
                || previous.intersection(glyph).is_some()
            {
                break;
            }
            clip = union(clip, glyph);
            center = y(glyph);
            previous = glyph;
        }
    }
    if clip == bounds || clip.area() > MAX_AREA || clip.area() > *budget || clip.height > 2048 {
        return None;
    }
    *budget -= clip.area();
    let axis = Axis {
        center: Point::center(clip),
        unit: Point(0., 1.),
        width: clip.height as f32,
        height: clip.width as f32,
    };
    let patch = stacked(frame, clip, axis, ink)?;
    if !regular(&patch.map, true) {
        return None;
    }
    Some((clip, axis, patch))
}
