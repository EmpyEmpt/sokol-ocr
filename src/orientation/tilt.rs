//! Recover shallow oblique labels without using the page layout or language.
//! A contour group from the horizontal pass often stops at the first space.
//! Fit a separate baseline to the full span, including previously accepted
//! fragments, and verify that the ink actually concentrates along that axis.

use super::{
    Candidate, MAX_PIXELS, MAX_STRIPS, Source, Strip, edges,
    geometry::{self, Axis, Point, union},
    glyph_count,
    ink::Ink,
    patch, quality,
};
use crate::{Frame, Line, Rect};

fn root(links: &mut [usize], mut i: usize) -> usize {
    while i != links[i] {
        links[i] = links[links[i]];
        i = links[i];
    }
    i
}

struct Span {
    clip: Rect,
    points: Vec<Point>,
}

fn spans(mut contours: Vec<edges::Contour>) -> Vec<Span> {
    contours.retain(|c| {
        let r = c.bounds;
        r.height <= 144
            && r.height >= 2
            && r.width <= 2048
            && (r.width < 5 * r.height || c.ink >= 4 * r.width as usize)
            && (r.area() < 1024 || c.ink as u64 * 8 >= r.area())
    });
    contours.sort_unstable_by_key(|c| (c.bounds.x, c.bounds.y));
    let mut links = (0..contours.len()).collect::<Vec<_>>();
    // Bound the near-neighbor search on dense texture. Give up on the
    // extra proposals instead of treating a partial scan as a whole row.
    let mut budget = 1 << 17;
    for (i, c) in contours.iter().enumerate() {
        let a = c.bounds;
        for (j, p) in contours.iter().enumerate().skip(i + 1) {
            let b = p.bounds;
            let gap = b.x.saturating_sub(a.right());
            if gap > 144 {
                break;
            }
            if budget == 0 {
                return Vec::new();
            }
            budget -= 1;
            let em = a.height.max(b.height);
            if gap > em || a.y.max(b.y) >= a.bottom().min(b.bottom()) {
                continue;
            }
            // Only join across the baseline. Overlapping x intervals often
            // belong to different rows, especially in closely set lists.
            let across = (2 * a.y + a.height).abs_diff(2 * b.y + b.height);
            let along = (2 * a.x + a.width).abs_diff(2 * b.x + b.width);
            if across > em + along / 4 {
                continue;
            }
            let left = root(&mut links, i);
            let right = root(&mut links, j);
            links[right] = left;
        }
    }
    let mut slots = vec![None; contours.len()];
    let mut result = Vec::<Span>::new();
    for (i, mut contour) in contours.into_iter().enumerate() {
        let r = root(&mut links, i);
        let id = *slots[r].get_or_insert_with(|| {
            result.push(Span {
                clip: contour.bounds,
                points: Vec::new(),
            });
            result.len() - 1
        });
        let g = &mut result[id];
        g.clip = union(g.clip, contour.bounds);
        g.points.append(&mut contour.points);
    }
    result
}

// Measure local density in neighboring scanlines. Linear binning keeps the
// objective continuous as the normal rotates between source pixels.
fn density(points: &[Point], center: Point, slope: f32, hist: &mut [f32]) -> f32 {
    hist.fill(0.);
    let mid = hist.len() as f32 * 0.5;
    for &p in points {
        let d = p - center;
        let v = d.1 - slope * d.0 + mid;
        let j = v as usize;
        let a = v - j as f32;
        hist[j] += 1. - a;
        hist[j + 1] += a;
    }
    hist.windows(2).map(|p| (p[0] + p[1]).powi(2)).sum()
}

fn axis(span: &Span, budget: &mut usize) -> Option<Axis> {
    let r = span.clip;
    if r.width < 24
        || r.width > 2048
        || r.height < 7
        || r.width < 2 * r.height
        || r.height > 512
        || span.points.len() < r.width as usize
    {
        return None;
    }
    *budget = budget.checked_sub(span.points.len())?;
    let rough = geometry::principal(&span.points);
    let slope = rough.unit.1 / rough.unit.0;
    let rise = slope.abs() * r.width as f32;
    if !(0.02..0.34).contains(&slope.abs()) || rise < 0.38 * rough.height {
        return None;
    }
    // The points lie within the clip. For slopes below one, the full
    // extent on its normal is bounded by the sum of the two dimensions.
    let mut hist = vec![0.; (r.height + r.width + 8) as usize];
    let center = Point::center(r);
    let zero = density(&span.points, center, 0., &mut hist);
    let mut best = zero;
    let mut fit = 0.;
    let dx = r.width as f32;
    // A one-pixel change at either end of the line is enough to find
    // the local optimum around the second-moment estimate.
    let radius = (rough.height * 0.5).clamp(4., 24.) as i32;
    for d in -radius..=radius {
        let k = slope + d as f32 / dx;
        if k.abs() > 0.34 || k * slope <= 0. {
            continue;
        }
        let score = density(&span.points, center, k, &mut hist);
        if score > best {
            best = score;
            fit = k;
        }
    }
    if best < zero * 1.08 || fit.abs() < 0.025 {
        return None;
    }
    let unit = Point(1., fit).times((1. + fit * fit).sqrt().recip());
    let a = geometry::project(&span.points, unit);
    if !(6.0..=144.0).contains(&a.height)
        || a.width < 3. * a.height
        || a.width > 38. * a.height
        || a.width * a.unit.1.abs() < 0.45 * a.height
    {
        return None;
    }
    Some(a)
}

// The edge search can miss a thin punctuation mark or the entire
// beginning of a low-contrast word. Trace the fitted baseline directly
// in the original pixels out to the first genuine whitespace gutter.
fn endpoints(frame: Frame<'_>, axis: Axis, ink: &Ink) -> Axis {
    let half = axis.width * 0.5;
    let radius = (axis.height * 0.6).ceil() as i32;
    let reach = |sign: f32| {
        let mut covered = 0;
        for i in 1..=(axis.height * 12.).min(1024.) as i32 {
            let at = axis.center + axis.unit.times(sign * (half + i as f32));
            if at.0 < 0. || at.1 < 0. || at.0 >= frame.width as f32 || at.1 >= frame.height as f32 {
                break;
            }
            if (-radius..=radius).any(|j| {
                let v = at + axis.unit.normal().times(j as f32);
                if v.0 < 0. || v.1 < 0. || v.0 >= frame.width as f32 || v.1 >= frame.height as f32 {
                    return false;
                }
                let k = v.1 as usize * frame.stride + v.0 as usize * 4;
                ink.level(frame.pixels[k..k + 4].try_into().unwrap()) > ink.peak / 4
            }) {
                covered = i;
            } else if (i - covered) as f32 > axis.height {
                break;
            }
        }
        covered as f32
    };
    let (a, b) = (reach(-1.), reach(1.));
    Axis {
        center: axis.center + axis.unit.times(0.5 * (b - a)),
        width: axis.width + a + b,
        ..axis
    }
}

pub(super) type Proposal = (Strip, Candidate);

pub(super) fn prepare(frame: Frame<'_>) -> Vec<Proposal> {
    let mut proposals = Vec::new();
    if frame.width < 24 || frame.height < 8 || frame.bounds().area() > 6 * 1024 * 1024 {
        return proposals;
    }
    // A weak stroke can be interrupted at either antialiased edge.
    // Preserve the strong horizontal reader's mask and its pruning policy.
    let mask = edges::prepare_at(frame, 32);
    let groups = spans(edges::find(frame, &[], Some(mask)));
    let mut pixels = MAX_PIXELS / 2;
    let mut points = 1 << 18;
    for g in groups {
        if proposals.len() >= MAX_STRIPS {
            break;
        }
        let Some(mut axis) = axis(&g, &mut points) else {
            continue;
        };
        let cost = g.clip.area();
        if cost > pixels {
            continue;
        }
        pixels -= cost;
        let Some(ink) = Ink::new(frame, axis) else {
            continue;
        };
        // Include detached dots, descenders and terminal punctuation.
        // Long blank runs are rejected by the ordinary strip preparation.
        axis = endpoints(frame, axis, &ink);
        if axis.width > 40. * axis.height || axis.width > 2048. {
            continue;
        }
        let margin = axis.height * 0.4;
        axis.width += 2. * margin;
        axis.height += margin;
        let half_x = 0.5 * (axis.unit.0 * axis.width + axis.unit.1.abs() * axis.height);
        let half_y = 0.5 * (axis.unit.1.abs() * axis.width + axis.unit.0 * axis.height);
        let left = (axis.center.0 - half_x).floor() as u32;
        let top = (axis.center.1 - half_y).floor() as u32;
        let right = ((axis.center.0 + half_x).ceil() as u32).min(frame.width);
        let bottom = ((axis.center.1 + half_y).ceil() as u32).min(frame.height);
        if left >= right || top >= bottom {
            continue;
        }
        let clip = Rect::new(left, top, right - left, bottom - top);
        let pixels_needed = (axis.width * axis.height) as u64;
        if pixels_needed > pixels {
            continue;
        }
        pixels -= pixels_needed;
        let [Some(item), _] = patch::rotated(frame, axis, true, &ink) else {
            continue;
        };
        let candidate = Candidate {
            axis,
            clip,
            map: item.map,
            y: 0,
            source: Source::Direct,
        };
        proposals.push((item.strip, candidate));
    }
    proposals
}

pub(super) fn resolve(lines: &mut Vec<Line>, candidates: &[Candidate], mut added: Vec<Line>) {
    added.sort_by(|a, b| quality(b).total_cmp(&quality(a)));
    for mut line in added {
        let c = &candidates[line.rect.y as usize];
        let q = quality(&line);
        let n = glyph_count(&line);
        c.map.restore(&mut line, c.y, c.clip);
        let covered = |l: &Line| {
            c.competes(l)
                && line
                    .rect
                    .intersection(l.rect)
                    .is_some_and(|p| p.area() * 3 >= l.rect.area() * 2)
        };
        let mut count = 0;
        let mut longest = 0;
        let mut prior = 0.0f32;
        let mut same = false;
        let mut most = 0;
        for old in lines.iter().filter(|l| covered(l)) {
            count += 1;
            longest = longest.max(old.rect.width);
            prior = prior.max(quality(old));
            // Genuine extensions must add letters or numbers. Extra dashes
            // from the edge of a surrounding panel are not supporting text.
            most = most.max(glyph_count(old));
            same |= old.text == line.text
                || quality(old) > 0.90
                    && old
                        .text
                        .chars()
                        .filter(|ch| ch.is_alphanumeric())
                        .eq(line.text.chars().filter(|ch| ch.is_alphanumeric()));
        }
        let extends = (longest * 4 < line.rect.width * 3
            || count >= 2 && longest < line.rect.width)
            && count > 0;
        if extends && n <= most {
            continue;
        }
        if same
            || n < 3
            || q < 0.87
            || (count == 0 && q < 0.92)
            || (count != 0 && !extends && q < prior + 0.02)
            || (count != 0 && extends && q < 0.92 && prior > q)
            || lines.iter().any(|old| c.competes(old) && !covered(old))
        {
            continue;
        }
        lines.retain(|l| !covered(l));
        lines.push(line);
    }
}
