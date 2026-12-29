//! Recover a word cut away from a tilted line or a pair of rows fused
//! by a close diagonal contact. Two independent fits determine a common
//! normal. In that coordinate frame the gutters become straight again.
use super::geometry::{Axis, Group, Point, project};
use crate::Rect;

const MAX_NEW: usize = 32;
const MAX_POINTS: usize = 64 * 1024;

#[derive(Clone, Copy)]
struct Sample {
    p: Point,
    u: i32,
    v: i32,
}

fn nearby(a: Axis, b: Axis) -> bool {
    let h = a.height.max(b.height);
    let delta = a.center - b.center;
    let across = delta.dot(a.unit.normal()).abs();
    a.height.min(b.height) * 2. > h
        && b.unit.dot(a.unit.normal()).abs() < 0.095
        && across > h * 1.1
        && across < h * 6.0
        && delta.dot(a.unit).abs() < (a.width + b.width) * 0.55
}

fn boxes(row: &[Sample], axis: Axis) -> Option<(Rect, Axis)> {
    let width = row.last()?.u - row.first()?.u;
    if width < 16 || row.len() < width as usize {
        return None;
    }
    let h = axis.height;
    let mut lo = Point(f32::MAX, f32::MAX);
    let mut hi = Point(f32::MIN, f32::MIN);
    let points = row
        .iter()
        .map(|s| {
            let p = s.p;
            lo = Point(lo.0.min(p.0), lo.1.min(p.1));
            hi = Point(hi.0.max(p.0), hi.1.max(p.1));
            p
        })
        .collect::<Vec<_>>();
    let fitted = project(&points, axis.unit);
    if fitted.height < 6.
        || fitted.height < 0.52 * h
        || fitted.height > 1.65 * h
        || fitted.width < 1.85 * fitted.height
        || fitted.width > 35. * fitted.height
        || fitted.width > 2048.
        || fitted.height > 144.
        || lo.0 >= hi.0
        || lo.1 >= hi.1
    {
        return None;
    }
    let r = Rect::new(
        lo.0 as u32,
        lo.1 as u32,
        (hi.0 - lo.0) as u32,
        (hi.1 - lo.1) as u32,
    );
    Some((r, fitted))
}

fn repeated(a: Rect, b: Rect) -> bool {
    a.intersection(b)
        .is_some_and(|r| r.area() * 10 >= a.area().max(b.area()) * 9)
}

pub(super) fn separate(groups: &[(Rect, Axis)], contours: &[Group]) -> Vec<(Rect, Axis)> {
    let mut out = Vec::new();
    if groups.len() < 2 || groups.len() > 128 || contours.len() > 512 {
        return out;
    }
    let mut seeds = groups
        .iter()
        .map(|&(_, a)| a)
        .filter(|a| a.width >= a.height * 2.75 && a.height < 90. && a.unit.1.abs() > 0.055)
        .collect::<Vec<_>>();
    seeds.sort_unstable_by(|a, b| b.width.total_cmp(&a.width));
    let mut used = vec![false; seeds.len()];
    let mut budget = MAX_POINTS;
    let mut samples = Vec::new();
    for (i, &seed) in seeds.iter().enumerate() {
        if used[i] || !seeds[i + 1..].iter().any(|&a| nearby(seed, a)) {
            continue;
        }
        let h = seed.height;
        let reach = 6.8 * h;
        let span = seed.width * 0.5 + 6. * h;
        let n = seed.unit.normal();
        for (j, &other) in seeds.iter().enumerate().skip(i + 1) {
            if nearby(seed, other) {
                used[j] = true;
            }
        }
        let xspan = seed.unit.0.abs() * span + n.0.abs() * reach;
        let yspan = seed.unit.1.abs() * span + n.1.abs() * reach;
        samples.clear();
        for g in contours {
            let r = g.bounds;
            let d = Point::center(r) - seed.center;
            if d.0.abs() > xspan + r.width as f32 * 0.5 || d.1.abs() > yspan + r.height as f32 * 0.5
            {
                continue;
            }
            if g.points.len() > budget {
                return out;
            }
            budget -= g.points.len();
            for &p in &g.points {
                let d = p - seed.center;
                let u = d.dot(seed.unit);
                let v = d.dot(n);
                if u.abs() <= span && v.abs() <= reach {
                    samples.push(Sample {
                        p,
                        u: u.round() as i32,
                        v: v.round() as i32,
                    });
                }
            }
        }
        let across = (0.2 * h).round() as i32;
        let along = (0.85 * h).round() as i32;
        samples.sort_unstable_by_key(|s| s.v);
        for band in samples.chunk_by_mut(|a, b| b.v - a.v <= across) {
            let height = (band[band.len() - 1].v - band[0].v) as f32;
            if height > h * 1.7 || height < h * 0.5 {
                continue;
            }
            band.sort_unstable_by_key(|s| s.u);
            for row in band.chunk_by(|a, b| b.u - a.u <= along) {
                if row[0].u as f32 <= -span + 1. || row[row.len() - 1].u as f32 >= span - 1. {
                    continue;
                }
                let Some((r, a)) = boxes(row, seed) else {
                    continue;
                };
                if groups.iter().chain(&out).any(|&(b, old)| {
                    repeated(r, b)
                        || (a.width < old.width
                            && a.height * 1.4 >= old.height
                            && a.unit.dot(old.unit.normal()).abs() < 0.075
                            && (a.center - old.center).dot(old.unit.normal()).abs() * 4.
                                < old.height
                            && r.intersection(b)
                                .is_some_and(|q| q.area() * 10 >= r.area() * 9))
                }) {
                    continue;
                }
                out.push((r, a));
                if out.len() == MAX_NEW {
                    return out;
                }
            }
        }
    }
    out
}
