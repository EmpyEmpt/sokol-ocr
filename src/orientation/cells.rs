//! Group strokes into square cells before placing each upright character
//! on a common baseline. A syllable block may have several disjoint runs,
//! unlike a Latin letter. The script and cell count are checked after OCR.
use super::{
    geometry::{Axis, Group, Point, union},
    ink::Ink,
    patch::Patch,
    stack,
};
use crate::{Frame, Rect};

pub(super) struct Reading {
    pub clip: Rect,
    pub axis: Axis,
    pub patch: Patch,
}

pub(super) fn square(ch: char) -> bool {
    matches!(ch, 'ぁ'..='ヿ' | '㐀'..='鿿' | '가'..='힣')
}

fn upright(bounds: Rect, vertical: bool) -> Axis {
    Axis {
        center: Point::center(bounds),
        unit: if vertical {
            Point(0., 1.)
        } else {
            Point(1., 0.)
        },
        width: if vertical {
            bounds.height
        } else {
            bounds.width
        } as f32,
        height: if vertical {
            bounds.width
        } else {
            bounds.height
        } as f32,
    }
}

fn extent(r: Rect, vertical: bool) -> (u32, u32) {
    if vertical {
        (r.y, r.bottom())
    } else {
        (r.x, r.right())
    }
}

fn gap(a: Rect, b: Rect, vertical: bool) -> u32 {
    extent(b, vertical).0.saturating_sub(extent(a, vertical).1)
}

fn center_gap(a: Rect, b: Rect, vertical: bool) -> u32 {
    let (a0, a1) = extent(a, vertical);
    let (b0, b1) = extent(b, vertical);
    (b0 + b1 - a0 - a1) / 2
}

// An isolated horizontal dash may be a Japanese vowel length mark.
// Its height does not determine the size of the neighboring characters.
fn dash(r: Rect, em: u32) -> bool {
    r.height * 3 < em && r.width * 2 > em && r.width * 3 < em * 4
}

// Minimize the size mismatch over all legal ways of rejoining adjacent
// disjoint strokes. Barriers come from large blank runs, not Unicode.
fn partition(runs: &[Rect], vertical: bool, em: u32) -> Option<Vec<Rect>> {
    let n = runs.len();
    if !(2..=64).contains(&n) || !(8..=144).contains(&em) {
        return None;
    }
    let mut scores = vec![f32::INFINITY; n + 1];
    let mut prev = vec![0; n + 1];
    scores[0] = 0.;
    for i in 0..n {
        if !scores[i].is_finite() {
            continue;
        }
        let mut r = runs[i];
        let mut barrier = 0;
        for j in i..n.min(i + 8) {
            if j > i {
                let d = gap(r, runs[j], vertical);
                if d * 4 > em {
                    break;
                }
                barrier += d;
                r = union(r, runs[j]);
            }
            if r.width * 3 > 4 * em || r.height * 3 > 4 * em {
                break;
            }
            let shape = if vertical && dash(r, em) {
                0.35
            } else {
                if r.width * 2 < em || r.height * 2 < em {
                    continue;
                }
                let aspect = r.width as f32 / r.height as f32;
                if !(0.52..=1.6).contains(&aspect) {
                    continue;
                }
                let w = r.width as f32 / em as f32;
                let h = r.height as f32 / em as f32;
                (w - 0.92).abs() + (h - 1.).abs()
            };
            let cost = scores[i] + shape + barrier as f32 / em as f32;
            if cost < scores[j + 1] {
                scores[j + 1] = cost;
                prev[j + 1] = i;
            }
        }
    }
    if !scores[n].is_finite() {
        return None;
    }
    let mut cells = Vec::new();
    let mut end = n;
    while end > 0 {
        let start = prev[end];
        cells.push(runs[start..end].iter().copied().reduce(union)?);
        end = start;
    }
    cells.reverse();
    if !(2..=24).contains(&cells.len()) || scores[n] > 0.48 * cells.len() as f32 {
        return None;
    }
    Some(cells)
}

fn from_runs(mask: &[u8], bounds: Rect, runs: &[Rect], vertical: bool) -> Option<Reading> {
    let em = if vertical {
        bounds.width
    } else {
        let mut heights = runs.iter().map(|r| r.height).collect::<Vec<_>>();
        let rank = heights.len() * 3 / 4;
        if heights.is_empty() {
            return None;
        }
        *heights.select_nth_unstable(rank).1
    };
    let cells = partition(runs, vertical, em)?;
    let first = Point::center(cells[0]);
    let last = Point::center(*cells.last()?);
    let delta = last - first;
    let length = delta.dot(delta).sqrt();
    if length < em as f32 * 0.68 {
        return None;
    }
    let unit = delta.times(1. / length);
    if !vertical && (!(0.20..=0.76).contains(&unit.1.abs()) || unit.0 <= 0.) {
        return None;
    }
    if vertical && unit.0.abs() > 0.22 {
        return None;
    }
    // Avoid reinterpreting a table of unrelated small icons as a phrase.
    for &r in &cells {
        let d = Point::center(r) - first;
        if d.dot(unit.normal()).abs() > em as f32 * 0.38 {
            return None;
        }
    }
    let mut steps = cells
        .windows(2)
        .map(|p| center_gap(p[0], p[1], vertical))
        .collect::<Vec<_>>();
    steps.sort_unstable();
    let pitch = steps[(steps.len() - 1) / 2];
    let mut spacing = Vec::with_capacity(cells.len() - 1);
    for pair in cells.windows(2) {
        let distance = center_gap(pair[0], pair[1], vertical);
        if distance * 5 < 3 * em || distance * 5 > 21 * em {
            return None;
        }
        let space = if vertical {
            distance * 5 > pitch * 8 && distance * 2 > em * 3
        } else {
            // In a horizontal sequence the side bearings are small.
            // A word space need not double the distance between centers.
            gap(pair[0], pair[1], false) * 5 > em * 2
        };
        spacing.push(if space {
            (em * 3 / 5).max(2)
        } else {
            (em / 10).max(1)
        });
    }
    let bottoms = cells
        .iter()
        .map(|r| {
            if vertical && !dash(*r, em) && r.height * 4 < 3 * em {
                // Small kana sit below the centers of full-size characters.
                em as i32
            } else {
                ((em + r.height) / 2) as i32
            }
        })
        .collect::<Vec<_>>();
    let patch = stack::assemble(mask, bounds, &cells, em, &spacing, &bottoms)?;
    let clip = cells
        .iter()
        .copied()
        .reduce(union)?
        .translated(bounds.x, bounds.y);
    let axis = Axis {
        center: Point::center(clip),
        unit,
        width: length + em as f32,
        height: em as f32,
    };
    Some(Reading { clip, axis, patch })
}

// A control aligned with a vertical label can join the same foreground
// group. Recover runs of regularly spaced full-size characters separately.
fn regular(runs: &[Rect], em: u32) -> Option<&[Rect]> {
    let square = |r: Rect| r.height * 4 >= 3 * em && r.height * 4 <= 5 * em && r.width * 2 >= em;
    let mut best = 2;
    let mut result = None;
    for (i, &first) in runs.iter().enumerate() {
        if i + best >= runs.len() || !square(first) {
            continue;
        }
        let pitch = center_gap(first, runs[i + 1], true);
        if pitch < em || pitch > 2 * em {
            continue;
        }
        let mut j = i + 1;
        while j < runs.len()
            && square(runs[j])
            && center_gap(runs[j - 1], runs[j], true).abs_diff(pitch) * 5 <= pitch
        {
            j += 1;
        }
        if j - i > best && j - i < runs.len() {
            best = j - i;
            result = Some(&runs[i..j]);
        }
    }
    result
}

fn sample(frame: Frame<'_>, r: Rect, vertical: bool, budget: &mut u64, output: &mut Vec<Reading>) {
    if r.area() > *budget || r.area() > stack::MAX_AREA || output.len() >= 48 {
        return;
    }
    *budget -= r.area();
    let Some(ink) = Ink::new(frame, upright(r, vertical)) else {
        return;
    };
    let mask = ink.tile(frame, r);
    let runs = stack::segment(&mask, r, vertical, ink.peak / 2);
    if runs.len() < 2 || runs.len() > 64 {
        return;
    }
    if let Some(reading) = from_runs(&mask, r, &runs, vertical) {
        output.push(reading);
    } else if vertical
        && let Some(part) = regular(&runs, r.width)
        && let Some(reading) = from_runs(&mask, r, part, true)
    {
        output.push(reading);
    }
}

fn near(a: Rect, b: Rect) -> bool {
    a.intersection(b)
        .is_some_and(|x| x.area() * 10 > 9 * a.area().max(b.area()))
}

// The contour stage can lose the connection between syllables with very
// different internal stroke layouts. Reconnect whole cells by center column.
fn columns(groups: &[Group]) -> Vec<Rect> {
    let mut seeds = groups
        .iter()
        .map(|g| g.bounds)
        .filter(|r| {
            (9..=144).contains(&r.width)
                && r.height * 2 >= r.width
                && r.height <= 20 * r.width
                && r.height <= 2048
        })
        .take(512)
        .collect::<Vec<_>>();
    seeds.sort_unstable_by_key(|r| (r.y, r.x));
    let mut proposals = Vec::new();
    for (i, &seed) in seeds.iter().enumerate() {
        let mut r = seed;
        let mut count = 1;
        let mut tall = r.height >= 2 * r.width;
        for &s in &seeds[i + 1..] {
            if s.y > r.bottom() + 4 * seed.width {
                break;
            }
            if s.y < r.bottom() || s.width * 3 < 2 * seed.width || s.width * 2 > 3 * seed.width {
                continue;
            }
            if (Point::center(seed).0 - Point::center(s).0).abs() > seed.width as f32 * 0.22 {
                continue;
            }
            let trial = union(r, s);
            if trial.width * 3 > 4 * seed.width || trial.height > 2048 {
                continue;
            }
            r = trial;
            tall |= s.height >= 2 * s.width;
            count += 1;
        }
        if (count >= 3 || (count == 2 && tall))
            && !proposals
                .iter()
                .any(|&v: &Rect| v.intersection(r) == Some(r))
        {
            proposals.push(r);
        }
    }
    proposals
}

// A thin horizontal stroke aligned with the next position in a vertical
// column may survive the detector as a separate graphic.
fn following_bar(r: Rect, groups: &[Group]) -> Option<Rect> {
    groups
        .iter()
        .map(|g| g.bounds)
        .filter(|b| {
            b.y >= r.bottom()
                && b.y - r.bottom() <= r.width * 2
                && dash(*b, r.width)
                && (Point::center(r).0 - Point::center(*b).0).abs() <= r.width as f32 * 0.18
        })
        .min_by_key(|b| b.y)
}

// A nearly square group can contain a short oblique label above or
// below a different line. Require a clear gutter across the whole group.
fn bands(frame: Frame<'_>, r: Rect, budget: &mut u64, output: &mut Vec<Reading>) {
    if r.width < 24 || r.width > 384 || r.area() > *budget {
        return;
    }
    *budget -= r.area();
    let Some(ink) = Ink::new(frame, upright(r, true)) else {
        return;
    };
    let data = ink.tile(frame, r);
    let bands = stack::segment(&data, r, true, ink.peak / 2);
    if !(2..=6).contains(&bands.len())
        || !bands
            .windows(2)
            .any(|p| gap(p[0], p[1], true) * 5 >= r.width)
    {
        return;
    }
    for band in bands {
        if band.width * 4 >= 5 * band.height
            && band.width <= 3 * band.height
            && band.width * 4 >= 3 * r.width
            && band.height >= 18
        {
            sample(frame, band.translated(r.x, r.y), false, budget, output);
        }
    }
}

// A large character may merge with the background edges while a neighbor
// remains separate. Only try a local foreground projection around dense
// square contours where the missing character could fit.
fn pair(frame: Frame<'_>, r: Rect, budget: &mut u64, output: &mut Vec<Reading>) {
    let em = r.height.max(r.width);
    if !(16..=144).contains(&em) || r.width.min(r.height) * 4 < 3 * em || output.len() >= 48 {
        return;
    }
    let x = r.x.saturating_sub(5 * em / 4);
    let y = r.y.saturating_sub(3 * em / 4);
    let w = (r.right() + 5 * em / 4).min(frame.width) - x;
    let h = (r.bottom() + 3 * em / 4).min(frame.height) - y;
    let window = Rect::new(x, y, w, h);
    if window.area() > *budget {
        return;
    }
    *budget -= window.area();
    let Some(ink) = Ink::new(frame, upright(r, true)) else {
        return;
    };
    let mask = ink.tile(frame, window);
    let runs = stack::segment(&mask, window, false, ink.peak / 2);
    if !(2..=8).contains(&runs.len()) {
        return;
    }
    if let Some(reading) = from_runs(&mask, window, &runs, false)
        && reading
            .clip
            .intersection(r)
            .is_some_and(|hit| hit.area() * 2 > r.area())
    {
        output.push(reading);
    }
}

// A large blank between words may divide a staircased sequence. Check for
// continuations only after a stable pitch and baseline have been found.
fn continuation(reading: &Reading, groups: &[Group]) -> Option<Rect> {
    let r = reading.clip;
    let axis = reading.axis;
    let em = axis.height as u32;
    if axis.width < axis.height * 3. || axis.unit.0 < 0.6 {
        return None;
    }
    let mut extended = r;
    for b in groups.iter().map(|g| g.bounds) {
        if b.width < em / 2 || b.height < em / 2 || b.height > em * 3 || b.width > em * 4 {
            continue;
        }
        if !(b.x >= r.right() && b.x <= r.right() + 2 * em
            || b.right() <= r.x && b.right() + 2 * em >= r.x)
        {
            continue;
        }
        let d = Point::center(b) - axis.center;
        if d.dot(axis.unit.normal()).abs() < 0.5 * axis.height {
            extended = union(extended, b);
        }
    }
    (extended != r).then_some(extended)
}

pub(super) fn candidates(
    frame: Frame<'_>,
    groups: &[Group],
    budget: &mut u64,
    recover: bool,
) -> Vec<Reading> {
    let mut output = Vec::new();
    for r in columns(groups) {
        sample(frame, r, true, budget, &mut output);
    }
    if !recover {
        return output;
    }
    for g in groups {
        let r = g.bounds;
        if r.width < 12 || r.height < 10 || r.width.max(r.height) > 2048 {
            continue;
        }
        let vertical = r.height * 5 >= r.width * 8 && r.width <= 144;
        let diagonal = r.width * 4 > 5 * r.height && r.height >= 18 && r.width < 8 * r.height;
        if !vertical && !diagonal {
            if r.width * 4 >= 2 * r.height {
                bands(frame, r, budget, &mut output);
                if g.dense() {
                    pair(frame, r, budget, &mut output);
                }
            }
            continue;
        }
        if output.iter().any(|v| near(v.clip, r)) {
            continue;
        }
        let n = output.len();
        sample(frame, r, vertical, budget, &mut output);
        if !vertical
            && let Some(section) = output.get(n)
            && let Some(extended) = continuation(section, groups)
        {
            sample(frame, extended, false, budget, &mut output);
        }
        if vertical
            && r.height >= 3 * r.width
            && let Some(bar) = following_bar(r, groups)
        {
            sample(frame, union(r, bar), true, budget, &mut output);
        }
    }
    output
}
