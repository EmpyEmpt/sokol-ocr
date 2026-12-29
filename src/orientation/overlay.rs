//! Recover lettering fused to differently colored background artwork.
//! A bright neutral mark reaches all three channels. A dark one lowers all
//! three channels. Threshold their shared signal to separate the letters.
use super::{
    Candidate, MAX_STRIPS, edges,
    geometry::{self, Axis, Point},
    ink::Ink,
    patch::{self, Patch, Projection},
    quality, stack,
};
use crate::{Frame, Line, Rect, layout::Surface};

// Estimate the dominant background and require sparse foreground
// support on a colorful image before scanning every source pixel.
fn polarity(frame: Frame<'_>) -> Option<bool> {
    let mut dark = 0;
    let mut light = 0;
    let mut total = 0;
    let mut n = 0;
    let mut vivid = 0;
    for y in (0..frame.height as usize).step_by(9) {
        let start = frame.stride * y;
        let row = &frame.pixels[start..start + frame.width as usize * 4];
        for v in row.as_chunks::<4>().0.iter().step_by(13) {
            let lo = v[0].min(v[1]).min(v[2]);
            let hi = v[0].max(v[1]).max(v[2]);
            dark += usize::from(hi <= 75);
            light += usize::from(lo >= 180);
            vivid += usize::from(hi - lo >= 44);
            total += hi as usize + lo as usize;
            n += 1;
        }
    }
    let white = total < n * 255;
    let support = if white { light } else { dark };
    (support * 512 >= n && support * 5 < n && vivid * 100 >= n).then_some(white)
}

fn different(a: Rect, b: Rect) -> bool {
    a.intersection(b)
        .is_none_or(|v| v.area() * 10 < a.area().max(b.area()) * 9)
}

// A colored word beside a neutral one can disappear from the alternate
// mask. Keep the original read when adjacent contrasting strokes cross
// much of the same baseline height.
fn continuing(frame: Frame<'_>, axis: Axis, white: bool) -> bool {
    for sign in [-1., 1.] {
        let start = axis.center + axis.unit.times(axis.width * 0.5 * sign);
        let mut rows = 0;
        let mut count = 0;
        for i in -3..=3 {
            let at = start + axis.unit.normal().times(i as f32 * axis.height / 8.);
            let mut active = false;
            for j in 1..=7 {
                let p = at + axis.unit.times(j as f32 * axis.height * sign / 8.);
                if p.0 < 0. || p.1 < 0. || p.0 >= frame.width as f32 || p.1 >= frame.height as f32 {
                    continue;
                }
                let pixel = frame.pixel(p.0 as u32, p.1 as u32);
                let a = pixel[0].min(pixel[1]).min(pixel[2]);
                let b = pixel[0].max(pixel[1]).max(pixel[2]);
                let contrast = if white { b } else { 255 - a };
                if b - a > 60 && contrast > 158 {
                    active = true;
                    count += 1;
                }
            }
            rows += usize::from(active);
        }
        if rows >= 4 && (6..=34).contains(&count) {
            return true;
        }
    }
    false
}

// A trail of arrows has excellent pitch and a convincing contour. Do
// not retry it as a staircase when every tile has the same silhouette.
// Earlier readings, including genuine repeated text, remain eligible.
fn repeated(frame: Frame<'_>, tiles: &[(Rect, Rect)], ink: &Ink) -> bool {
    let Some(&(_, first)) = tiles.first() else {
        return false;
    };
    if tiles
        .iter()
        .any(|(_, r)| r.width.abs_diff(first.width) > 2 || r.height.abs_diff(first.height) > 2)
    {
        return false;
    }
    let signature = |r: Rect| {
        let mut bits = 0u64;
        for i in 0..64 {
            let x = r.x + (2 * (i % 8) + 1) * r.width / 16;
            let y = r.y + (2 * (i / 8) + 1) * r.height / 16;
            bits = (bits << 1) | u64::from(ink.level(frame.pixel(x, y)) >= ink.peak / 2);
        }
        bits
    };
    let shape = signature(first);
    tiles[1..]
        .iter()
        .all(|&(_, r)| (signature(r) ^ shape).count_ones() <= 12)
}

pub(super) fn recover(
    frame: Frame<'_>,
    lines: &[Line],
    axes: &[(Rect, Axis)],
    budget: &mut u64,
    existing: &[Candidate],
) -> Vec<(Rect, Axis, Patch)> {
    let Some(white) = polarity(frame) else {
        return Vec::new();
    };
    let mask = edges::neutral(frame, white);
    let groups = geometry::groups(edges::find(frame, lines, Some(mask)));
    let ink = Ink::overlay(white);
    let mut out = Vec::new();
    let limit = 36.min(MAX_STRIPS - existing.len());
    for g in groups {
        if out.len() >= limit {
            break;
        }
        let r = g.bounds;
        if !(6..=1600).contains(&r.width)
            || !(7..=1600).contains(&r.height)
            || r.area() > stack::MAX_AREA
            || lines.iter().any(|l| {
                quality(l) > 0.88
                    && r.intersection(l.rect)
                        .is_some_and(|p| p.area() * 4 > r.area().max(l.rect.area()) * 3)
            })
        {
            continue;
        }
        let axis = if let Some(a) = g.axis() {
            a
        } else if r.width * 5 >= r.height * 9
            && r.width <= 6 * r.height
            && r.height >= 9
            && g.dense()
        {
            Axis {
                center: Point::center(r),
                unit: Point(1., 0.),
                width: r.width as f32,
                height: r.height as f32,
            }
        } else {
            continue;
        };
        let level = axis.unit.1.abs() < 0.075;
        if !level
            && axes
                .iter()
                .any(|&(b, a)| !different(r, b) && a.unit.normal().dot(axis.unit).abs() < 0.03)
        {
            continue;
        }
        if continuing(frame, axis, white) {
            continue;
        }
        let cost = r.area() * 2;
        if cost > *budget {
            continue;
        }
        *budget -= cost;
        if !level && let Some(patch) = stack::stacked(frame, r, axis, &ink) {
            out.push((r, axis, patch));
        }
        let [a, b] = patch::rotated(frame, axis, true, &ink);
        if let Some(patch) = a {
            out.push((r, axis, patch));
        }
        if !level && let Some(patch) = b {
            out.push((r, axis, patch));
        }
    }
    // A block of colored artwork can fill the gaps between upright
    // letters even when its outer contour is already correct. Use that
    // envelope with the isolated ink. A regular pitch distinguishes this
    // from a slanted word whose letters are themselves rotated.
    let mut allowance = (*budget).min(stack::MAX_AREA);
    let known = |r: Rect, out: &[(Rect, Axis, Patch)]| {
        existing
            .iter()
            .any(|c| !different(c.clip, r) && matches!(c.map, Projection::Stacked(_)))
            || out
                .iter()
                .any(|(b, _, p)| !different(*b, r) && matches!(p.map, Projection::Stacked(_)))
    };
    for &(r, axis) in axes {
        if out.len() >= limit {
            break;
        }
        if axis.unit.1.abs() < 0.18
            || axis.unit.0.abs() < 0.50
            || r.area() > allowance
            || known(r, &out)
        {
            continue;
        }
        allowance -= r.area();
        *budget -= r.area();
        if let Some(patch) = stack::stacked(frame, r, axis, &ink)
            && stack::regular(&patch.map, false)
            && let Projection::Stacked(tiles) = &patch.map
            && let Some(bounds) = tiles.iter().map(|t| t.1).reduce(geometry::union)
            && !known(bounds, &out)
            && !repeated(frame, tiles, &ink)
        {
            out.push((bounds, axis, patch));
        }
    }
    out.truncate(limit);
    out
}
