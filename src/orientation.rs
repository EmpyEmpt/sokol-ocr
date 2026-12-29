//! Optional mixed-orientation OCR. Estimate each label's direction separately
//! so that horizontal, angled and upright text can coexist on the same screen.
//! Only the proposed strips go through the ordinary script and OCR pipeline.
#[cfg(target_os = "macos")]
mod atlas;
mod cells;
mod curve;
mod edges;
mod geometry;
mod ink;
mod layers;
pub(crate) use layers::remove_strokes;
mod overlay;
pub(crate) mod page;
mod parallel;
mod patch;
mod stack;
mod symbols;
mod tilt;
mod words;

use crate::{Frame, Line, Rect, preprocess::Prepared};
#[cfg(target_os = "macos")]
pub(crate) use atlas::recognize_masks;
use geometry::{Axis, Point};
use patch::Projection;

// The weak-contour search is independent of the horizontal recognizer.
// Run it on the existing orientation worker, never on a second worker.
pub(crate) struct SearchMask {
    normal: edges::SearchMask,
    shallow: Option<Vec<tilt::Proposal>>,
}

pub(crate) fn prepare(frame: Frame<'_>, tilt: bool) -> SearchMask {
    SearchMask {
        normal: edges::prepare(frame),
        shallow: tilt.then(|| tilt::prepare(frame)),
    }
}

// Keep the optional pass bounded on textured and graphical screens. One
// proposal can yield two readings along an axis plus one upright reading.
const MAX_STRIPS: usize = 128;
const MAX_PIXELS: u64 = 4 * 1024 * 1024;

/// One deskewed model window plus, on platforms with script routing, the
/// original mask from which other readers can prepare their own input.
pub(crate) struct Strip {
    pub(crate) pixels: Prepared,
    #[cfg(target_os = "macos")]
    mask: Vec<u8>,
    #[cfg(target_os = "macos")]
    width: u32,
    #[cfg(target_os = "macos")]
    heading: Heading,
}

#[cfg(target_os = "macos")]
enum Heading {
    Single,
    Paired(usize),
    Assembled,
}

/// Drop the inverted member of a pair only when both classifier readings
/// agree on the heading. A lone reverse read must not be confidently inverted.
/// Reassembled glyphs were already upright in the source.
/// Probabilities are in proposal order, before batching or script routing.
#[cfg(target_os = "macos")]
pub(crate) fn retain_headings(strips: &mut Vec<Strip>, probabilities: &[f32]) {
    if strips.len() != probabilities.len() {
        return;
    }
    strips.retain(|strip| {
        let id = strip.pixels.content.y as usize;
        let Some(&p) = probabilities.get(id) else {
            return true;
        };
        match strip.heading {
            Heading::Assembled => true,
            Heading::Single => p.is_nan() || p >= 0.05,
            Heading::Paired(other) => {
                !(p < 0.1 && probabilities.get(other).is_some_and(|&q| q > 0.9))
            }
        }
    });
}

#[derive(PartialEq)]
enum Source {
    Direct,
    Neutral,
    Cells,
    Reconnected,
    Continued,
    Isolated,
    ReversedBox,
}

struct Candidate {
    axis: Axis,
    clip: Rect,
    map: Projection,
    y: u32,
    source: Source,
}

fn overlaps(a: Rect, b: Rect) -> bool {
    a.intersection(b)
        .is_some_and(|r| r.area() * 2 >= a.area().min(b.area()))
}

fn quality(line: &Line) -> f32 {
    0.85 * line.confidence + 0.15 * line.weakest
}

fn glyph_count(line: &Line) -> usize {
    line.text.chars().filter(|ch| ch.is_alphanumeric()).count()
}

impl Candidate {
    // When the two directions have similar scores, favor the one which
    // explains more of the strip. A slanted label is more often upright.
    fn rank(&self, line: &Line) -> f32 {
        let coverage = glyph_count(line).min(12) as f32;
        // Preserve the original spacing when both a continuous strip
        // and a row of reassembled glyphs give similarly strong readings.
        let penalty = match self.map {
            Projection::Curved(_) => 0.01,
            Projection::Stacked(_) if self.source == Source::Cells => 0.015,
            Projection::Stacked(_) => 0.02,
            Projection::Rotated { .. } if self.source == Source::ReversedBox => 0.065,
            Projection::Rotated { step, .. } if step.0 < -0.15 && self.axis.unit.1.abs() > 0.08 => {
                0.06
            }
            _ => 0.,
        };
        // The chroma-suppressed version must already clear a stricter
        // acceptance threshold. On a colored stroke crossing small type,
        // either version can be cleaner, so compare accepted reads evenly.
        quality(line) + 0.002 * coverage - penalty
    }

    fn plausible(&self, line: &Line) -> bool {
        // A nearly level group can be a false detection on a row of controls.
        if (self.source == Source::Neutral || self.axis.unit.1.abs() < 0.105)
            && quality(line) < 0.95
        {
            return false;
        }
        // Separated table indices can form a regular column too. Do not
        // stitch them into one string, even if a zero was read as an O.
        if self.source == Source::Reconnected
            && line
                .text
                .chars()
                .filter(|ch| ch.is_alphabetic())
                .nth(1)
                .is_none()
        {
            return false;
        }
        let n = glyph_count(line);
        if self.source == Source::Isolated {
            // A small isolated patch can be one colored stroke, or the
            // neutral letters left over from a longer, multicolor label.
            let threshold = if n < 5 { 0.97 } else { 0.90 };
            return n >= 3
                && quality(line) > threshold
                && line
                    .text
                    .chars()
                    .filter(|ch| ch.is_alphabetic())
                    .nth(2)
                    .is_some();
        }
        if self.source == Source::Continued {
            let Projection::Stacked(tiles) = &self.map else {
                return false;
            };
            return quality(line) >= 0.94
                && n >= 4
                && line
                    .text
                    .chars()
                    .filter(|ch| ch.is_alphabetic())
                    .nth(2)
                    .is_some()
                && line.text.chars().filter(|c| !c.is_whitespace()).count() == tiles.len();
        }
        if matches!(self.map, Projection::Curved(_)) {
            return n >= 4 && quality(line) > 0.92;
        }
        let upright = matches!(self.map, Projection::Stacked(_));
        if let Projection::Stacked(tiles) = &self.map
            && (self.source == Source::Cells || tiles.len() == 2)
        {
            let mut chars = line.text.chars().filter(|ch| !ch.is_whitespace());
            return chars.clone().count() == tiles.len()
                && chars.all(cells::square)
                && quality(line) > if tiles.len() == 2 { 0.95 } else { 0.87 };
        }
        let min_quality = if upright && n >= 6 { 0.69 } else { 0.82 };
        let mut chars = line.text.chars();
        let first = chars.next();
        let pair = n == 2
            && !upright
            && quality(line) > 0.95
            && line.text.chars().all(char::is_alphabetic);
        (n >= 3 || pair)
            && chars.any(|ch| Some(ch) != first)
            && quality(line) >= min_quality
            && (upright || (n as f32) * self.axis.height * 1.55 >= self.axis.width)
    }

    // Labels on the same slanted axis can share most of their rectangular
    // envelope without sharing any ink. Project both strips onto each normal
    // before suppressing the lower-scoring reading as a duplicate.
    fn disjoint(&self, other: &Self) -> bool {
        if !matches!(self.map, Projection::Rotated { .. })
            || !matches!(other.map, Projection::Rotated { .. })
        {
            return false;
        }
        let a = self.axis;
        let b = other.axis;
        let delta = a.center - b.center;
        let sin = a.unit.dot(b.unit.normal()).abs();
        let cos = a.unit.dot(b.unit).abs();
        let separated = |a: Axis, b: Axis| {
            2. * delta.dot(a.unit.normal()).abs() > a.height + cos * b.height + sin * b.width
        };
        separated(a, b) || separated(b, a)
    }

    fn competes(&self, line: &Line) -> bool {
        // A diagonal's bounding rectangle includes large blank corners.
        // Leave horizontal text there intact even when the boxes intersect.
        let d = Point::center(line.rect) - self.axis.center;
        overlaps(line.rect, self.clip)
            && d.dot(self.axis.unit.normal()).abs() < self.axis.height * 0.8
    }
    fn preserve(&self, old: &Line, new: &Line) -> bool {
        if !self.competes(old) {
            return false;
        }
        // A nearby icon can turn an otherwise horizontal label into a
        // diagonal group. Keep the tighter box if the readings agree.
        if old.text == new.text && quality(old) > 0.8 && old.rect.area() * 3 < new.rect.area() * 2 {
            return true;
        }
        // A reliable substring is evidence for a longer oblique line
        // when the new reading preserves it in a much larger footprint.
        // A fragment can start with an inferred capital in the middle of
        // a real word. Trust case-insensitive agreement only at high quality.
        let extends = |whole: &str, part: &str| {
            whole
                .split_once(part)
                .is_some_and(|(x, y)| x.chars().chain(y.chars()).any(char::is_alphabetic))
        };
        let slant = self.axis.unit.1.abs();
        if (slant > 0.06
            || (slant > 0.02 && old.rect.area() * 2 < new.rect.area() && quality(new) > 0.98))
            && old.rect.area() * 4 < new.rect.area() * 3
            && quality(new) > 0.9
            && new.text != old.text
            && (extends(&new.text, &old.text)
                || (quality(new) > 0.99
                    && extends(&new.text.to_lowercase(), &old.text.to_lowercase())))
        {
            return false;
        }
        old.text.chars().count() >= 3
            && (old.rect.area() * 3 > new.rect.area() * 4 || quality(old) + 0.01 >= quality(new))
    }
}

enum Directions {
    Reverse,
    Both,
}

// Small differences in ascender and descender height can tilt an otherwise
// level fit. Only deskew if the change is substantial relative to the line
// height. For a level group we can still try a 180-degree reading if the
// normal pass found a weak match.
fn directions(
    axis: Axis,
    clip: Rect,
    lines: &[Line],
    mixed: bool,
    varied: bool,
) -> Option<Directions> {
    let slant = axis.unit.1.abs();
    let rise = slant * axis.width;
    if axis.width < 2.6 * axis.height
        && lines
            .iter()
            .any(|l| quality(l) > 0.7 && overlaps(l.rect, clip))
    {
        return None;
    }
    // With independent evidence of rotation elsewhere on the page,
    // a shallow slope can explain a missed or weak horizontal label. A
    // moderately strong read may still omit a tall accent or descender.
    if varied
        && (0.025..0.20).contains(&slant)
        && rise >= axis.height * 0.17
        && !lines.iter().any(|l| {
            quality(l) > 0.9
                && l.rect.intersection(clip).is_some_and(|r| {
                    let threshold = if quality(l) > 0.98 { 75 } else { 85 };
                    r.area() * 100 > clip.area().max(l.rect.area()) * threshold
                })
        })
    {
        return Some(Directions::Both);
    }
    if slant < 0.20 && (rise < axis.height * 0.32 || (clip.height as f32) < axis.height * 1.12) {
        // On a page with several independent oblique labels, a weak or
        // missing horizontal read can itself be upside down. Do not rely
        // on the horizontal detector to propose these regions.
        if lines.is_empty()
            || (mixed
                && !lines
                    .iter()
                    .any(|l| quality(l) > 0.90 && overlaps(l.rect, clip)))
        {
            return Some(Directions::Reverse);
        }
        return lines
            .iter()
            .any(|l| {
                quality(l) < 0.80
                    && l.rect
                        .intersection(clip)
                        .is_some_and(|r| r.area() * 3 >= l.rect.area().max(clip.area()) * 2)
            })
            .then_some(Directions::Reverse);
    }
    if slant < 0.20
        && rise < axis.height * 0.60
        && lines.iter().any(|l| {
            quality(l) > 0.90 && overlaps(l.rect, clip) && l.rect.width >= 2 * l.rect.height
        })
    {
        return None;
    }
    // A column of already legible tokens, such as a numeric table column,
    // is not a single upright or rotated label. Count narrow boxes only
    // when certain, since one sideways glyph can decode to multiple marks.
    if axis.unit.0.abs() < 0.25
        && lines
            .iter()
            .filter(|l| {
                quality(l) > 0.85
                    && glyph_count(l) >= 2
                    && (quality(l) > 0.95 || l.rect.width * 4 > l.rect.height * 6)
                    && l.rect
                        .intersection(clip)
                        .is_some_and(|r| r.area() * 4 >= 3 * l.rect.area())
            })
            .take(2)
            .count()
            >= 2
    {
        return None;
    }
    Some(Directions::Both)
}

fn candidates(
    frame: Frame<'_>,
    lines: &[Line],
    boxes: Vec<edges::Contour>,
) -> (Vec<Strip>, Vec<Candidate>) {
    let mut candidates = Vec::new();
    let mut rows = Vec::new();
    let mut budget = MAX_PIXELS;
    let contours = geometry::groups(boxes);
    let (groups, dense): (Vec<_>, Vec<_>) = contours
        .iter()
        .filter_map(|g| Some(((g.bounds, g.axis()?), g.dense())))
        .unzip();
    // Give the page-level cue weight only if multiple clear oblique
    // groups form a substantial fraction of the text. A lone slanted
    // icon on an otherwise level dashboard should not multiply the work.
    let tilted = groups
        .iter()
        .filter(|(_, a)| {
            a.width >= 3.0 * a.height && a.unit.0.abs() > 0.25 && a.unit.1.abs() > 0.25
        })
        .count();
    let mixed = tilted >= 2 && tilted * 4 >= lines.len().max(groups.len());
    let inclined = groups
        .iter()
        .filter(|(_, a)| a.width >= a.height * 2.6 && a.unit.1.abs() >= 0.2)
        .count();
    let sloping = groups
        .iter()
        .filter(|(_, a)| a.unit.1.abs() >= 0.025 && a.width * a.unit.1.abs() >= a.height * 0.17)
        .count();
    // Many weak fits on a dense page are more often ordinary text.
    // Ask for clear rotations among the sloping groups themselves.
    let varied =
        inclined * 8 >= sloping && sloping >= 2 && sloping * 4 >= lines.len().max(groups.len());
    let more = if inclined >= 2 || (sloping >= 3 && sloping * 2 >= groups.len()) {
        parallel::separate(&groups, &contours)
    } else {
        Vec::new()
    };
    let vertical = groups
        .iter()
        .filter(|(_, a)| a.width >= a.height * 2.6 && a.unit.0.abs() < 0.1)
        .count();
    // If several horizontal boxes produced weak readings, they can be
    // upside down. Reuse those boxes directly, even where contour grouping
    // joined one box to its neighbors. The heading model still screens
    // each reversed strip independently.
    let uncertain = lines
        .iter()
        .filter(|l| {
            let r = l.rect;
            r.width >= 2 * r.height && r.height >= 7 && quality(l) < 0.9
        })
        .count();
    let reverse =
        (uncertain >= 2 && inclined >= 2) || (uncertain >= 3 && uncertain * 3 >= lines.len());
    let flips = lines
        .iter()
        .filter_map(|line| {
            let r = line.rect;
            if !reverse
                || quality(line) > 0.975
                || r.width < 2 * r.height
                || !(7..=144).contains(&r.height)
                || r.width > 2048
                || r.width > r.height * 35
            {
                return None;
            }
            Some((
                r,
                Axis {
                    center: Point::center(r),
                    unit: Point(1., 0.),
                    width: r.width as f32,
                    height: r.height as f32,
                },
            ))
        })
        .take(24);
    let primary = groups.len();
    let geometric = primary + more.len();
    for (index, (clip, axis)) in groups.iter().copied().chain(more).chain(flips).enumerate() {
        if rows.len() + 3 > MAX_STRIPS {
            break;
        }
        let headings = if index >= geometric {
            if candidates
                .iter()
                .any(|c: &Candidate| c.clip == clip && c.axis.unit.1 == 0.)
            {
                continue;
            }
            Directions::Reverse
        } else if index < primary
            && axis.unit.1 == 0.
            && dense[index]
            && !lines.iter().any(|l| overlaps(l.rect, clip))
            && crate::preprocess::photo::uneven(frame, clip)
        {
            // Fine texture can connect an entire horizontal label to
            // surrounding artwork in the first, lower-contrast scan.
            // Keep the forward reading of an unclaimed dense contour.
            Directions::Both
        } else if let Some(headings) = directions(axis, clip, lines, mixed, varied) {
            headings
        } else {
            continue;
        };
        let area = clip.area().min(stack::MAX_AREA) + (axis.width * axis.height) as u64;
        if area > budget {
            continue;
        }
        budget -= area;
        let Some(ink) = ink::Ink::new(frame, axis) else {
            continue;
        };
        let both = matches!(headings, Directions::Both);
        let plain = ink.plain();
        let extra = plain.is_some() && both && rows.len() + 5 <= MAX_STRIPS && budget >= area;
        if extra {
            budget -= area;
        }
        for (neutral, ink) in [(false, plain.unwrap_or(ink)), (true, ink)]
            .into_iter()
            .take(1 + usize::from(extra))
        {
            let rotated = patch::rotated(frame, axis, both, &ink);
            #[cfg(target_os = "macos")]
            let rotated = {
                let [mut forward, mut reverse] = rotated;
                if let (Some(a), Some(b)) = (&mut forward, &mut reverse) {
                    a.strip.heading = Heading::Paired(rows.len() + 1);
                    b.strip.heading = Heading::Paired(rows.len());
                }
                [forward, reverse]
            };
            let stacked = if neutral || index >= primary {
                None
            } else {
                stack::stacked(frame, clip, axis, &ink)
            };
            for mut patch in rotated.into_iter().chain([stacked]).flatten() {
                // Recognizers can reorder or discard individual rows. Since the
                // strip has its own coordinate system, carry its ID in the y
                // coordinate until restore() projects the line and all words back.
                let y = patch.strip.pixels.content.y;
                patch.strip.pixels.content.y = candidates.len() as u32;
                rows.push(patch.strip);
                candidates.push(Candidate {
                    axis,
                    clip,
                    map: patch.map,
                    y,
                    source: if index >= geometric {
                        Source::ReversedBox
                    } else if neutral {
                        Source::Neutral
                    } else {
                        Source::Direct
                    },
                });
            }
        }
    }
    // Recover ambiguous or fragmented groups only where geometry has a
    // meaningful share of the page. Clean pairs and stacks have already
    // gone through the ordinary proposals above.
    let recover = lines.len() < 3 || rows.len() * 4 >= lines.len() || vertical >= 6;
    for cells::Reading {
        clip,
        axis,
        mut patch,
    } in cells::candidates(frame, &contours, &mut budget, recover)
    {
        if rows.len() >= MAX_STRIPS {
            break;
        }
        if candidates.iter().any(|old| {
            if let (Projection::Stacked(a), Projection::Stacked(b)) = (&old.map, &patch.map) {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.1 == b.1)
            } else {
                false
            }
        }) {
            continue;
        }
        let y = patch.strip.pixels.content.y;
        patch.strip.pixels.content.y = candidates.len() as u32;
        rows.push(patch.strip);
        candidates.push(Candidate {
            axis,
            clip,
            map: patch.map,
            y,
            source: Source::Cells,
        });
    }
    if !recover {
        return (rows, candidates);
    }
    for (clip, axis, mut patch) in stack::extensions(frame, &contours, &groups, &mut budget) {
        if rows.len() >= MAX_STRIPS {
            break;
        }
        let y = patch.strip.pixels.content.y;
        patch.strip.pixels.content.y = candidates.len() as u32;
        rows.push(patch.strip);
        candidates.push(Candidate {
            axis,
            clip,
            map: patch.map,
            y,
            source: Source::Reconnected,
        });
    }
    let additions = candidates
        .iter()
        .filter_map(|c| {
            if c.source != Source::Direct
                || c.axis.unit.0.abs() > 0.05
                || !matches!(c.map, Projection::Stacked(_))
            {
                return None;
            }
            let ink = ink::Ink::new(frame, c.axis)?;
            let (clip, axis, patch) =
                stack::continuation(frame, c.clip, c.axis, &c.map, &ink, &mut budget)?;
            if candidates
                .iter()
                .any(|other| other.clip == clip && matches!(other.map, Projection::Stacked(_)))
            {
                return None;
            }
            Some((clip, axis, patch))
        })
        .take(8)
        .collect::<Vec<_>>();
    for (clip, axis, mut patch) in additions {
        if rows.len() >= MAX_STRIPS {
            break;
        }
        let y = patch.strip.pixels.content.y;
        patch.strip.pixels.content.y = candidates.len() as u32;
        rows.push(patch.strip);
        candidates.push(Candidate {
            axis,
            clip,
            map: patch.map,
            y,
            source: Source::Continued,
        });
    }
    let chains = curve::chains(&contours);
    let mut arcs = 0;
    for g in chains.iter().chain(&contours) {
        if rows.len() + 2 > MAX_STRIPS || arcs >= 8 {
            break;
        }
        let Some((axis, patches)) = curve::curved(frame, g, &mut budget) else {
            continue;
        };
        #[cfg(target_os = "macos")]
        let patches = {
            let mut patches = patches;
            patches[0].strip.heading = Heading::Paired(rows.len() + 1);
            patches[1].strip.heading = Heading::Paired(rows.len());
            patches
        };
        for mut patch in patches {
            let y = patch.strip.pixels.content.y;
            patch.strip.pixels.content.y = candidates.len() as u32;
            rows.push(patch.strip);
            candidates.push(Candidate {
                axis,
                clip: g.bounds,
                map: patch.map,
                y,
                source: Source::Direct,
            });
        }
        arcs += 1;
    }
    // Existing strips have first claim on the model budget. A second
    // contour pass is worthwhile only in a scene with multiple rotations.
    if rows.len() < MAX_STRIPS
        && inclined >= 2
        && sloping >= 3
        && frame.width.min(frame.height) >= 6
        && frame.bounds().area() < 6 * 1024 * 1024
    {
        for (clip, axis, mut patch) in
            overlay::recover(frame, lines, &groups, &mut budget, &candidates)
        {
            if rows.len() >= MAX_STRIPS {
                break;
            }
            let y = patch.strip.pixels.content.y;
            patch.strip.pixels.content.y = candidates.len() as u32;
            rows.push(patch.strip);
            candidates.push(Candidate {
                axis,
                clip,
                map: patch.map,
                y,
                source: Source::Isolated,
            });
        }
    }
    (rows, candidates)
}

pub(crate) fn refine(
    frame: Frame<'_>,
    lines: &mut Vec<Line>,
    prepared: Option<SearchMask>,
    tilt: bool,
    recognize: impl FnOnce(Vec<Strip>) -> Result<Vec<Line>, String>,
) -> Result<(), String> {
    let (mask, shallow) = match prepared {
        Some(m) => (Some(m.normal), m.shallow),
        None => (None, None),
    };
    let boxes = edges::find(frame, lines, mask);
    let graphics = symbols::repeated(frame, &boxes);
    let (mut rows, mut candidates) = candidates(frame, lines, boxes);
    let initial = candidates.len();
    if tilt {
        let additional = shallow.unwrap_or_else(|| tilt::prepare(frame));
        for (mut strip, mut c) in additional {
            if rows.len() == MAX_STRIPS {
                break;
            }
            c.y = strip.pixels.content.y;
            strip.pixels.content.y = candidates.len() as u32;
            rows.push(strip);
            candidates.push(c);
        }
    }
    let mut proposed = if rows.is_empty() {
        Vec::new()
    } else {
        recognize(rows)?
    };
    if proposed
        .iter()
        .any(|line| line.rect.y as usize >= candidates.len())
    {
        return Err("Reader returned an unknown orientation strip".to_owned());
    }
    let mut additional = Vec::new();
    if initial < candidates.len() {
        (proposed, additional) = proposed
            .into_iter()
            .partition(|l| (l.rect.y as usize) < initial);
    }
    // Isolating bright or dark strokes can leave one perfectly clear
    // word from a multicolored line. Compare coverage against the other
    // readable strips before letting that fragment displace a longer read.
    let mut score = [0.; MAX_STRIPS];
    for line in &proposed {
        let i = line.rect.y as usize;
        let c = &candidates[i];
        score[i] = c.rank(line);
        if c.source != Source::Isolated {
            continue;
        }
        let n = glyph_count(line);
        let mut supported = 0.0f32;
        let partial = proposed.iter().any(|other| {
            let p = &candidates[other.rect.y as usize];
            if p.source == Source::Isolated
                || !overlaps(c.clip, p.clip)
                || p.disjoint(c)
                || !p.plausible(other)
            {
                return false;
            }
            let m = glyph_count(other);
            // A second mask can restore the missing end of a word. When
            // both strips agree on that word's beginning or end along
            // the same baseline, prefer the complete reading.
            if n > m
                && m >= 2
                && quality(line) > 0.94
                && quality(other) > 0.85
                && c.axis.unit.dot(p.axis.unit).abs() > 0.96
                && c.axis.width > p.axis.width + 0.2 * c.axis.height
                && c.axis.width < p.axis.width * 4.0
                && c.clip
                    .intersection(p.clip)
                    .is_some_and(|r| r.area() * 4 >= p.clip.area() * 3)
                && (line.text.starts_with(&other.text) || line.text.ends_with(&other.text))
                && {
                    // Repeated icons can satisfy any prefix length.
                    let mut letters = line.text.chars().filter(|ch| ch.is_alphabetic());
                    letters
                        .next()
                        .is_some_and(|first| letters.any(|c| c != first))
                }
            {
                supported = supported.max(p.rank(other) + 0.001);
            }
            c.clip.area() * 5 < p.clip.area() * 4 || n < m || (quality(other) > 0.96 && n == m)
        });
        score[i] = if partial {
            score[i] - 1.0
        } else {
            (score[i] - 0.005).max(supported)
        };
    }
    proposed.sort_by(|a, b| score[b.rect.y as usize].total_cmp(&score[a.rect.y as usize]));
    let mut accepted: Vec<(Line, &Candidate)> = Vec::new();
    for mut line in proposed {
        let c = &candidates[line.rect.y as usize];
        if !c.plausible(&line) {
            continue;
        }
        // The arc may include terminal punctuation just outside its
        // seed contour. Its fitted columns already track the real ink.
        let clip = if matches!(c.map, Projection::Curved(_)) {
            frame.bounds()
        } else {
            c.clip
        };
        c.map.restore(&mut line, c.y, clip);
        // Preserve individual horizontal numbers instead of concatenating
        // a stack of row indices. Rotated digits do not use this path.
        if matches!(c.map, Projection::Stacked(_))
            && line.text.chars().all(char::is_numeric)
            && lines
                .iter()
                .filter(|l| {
                    c.competes(l) && quality(l) > 0.85 && l.text.chars().all(char::is_numeric)
                })
                .take(2)
                .count()
                >= 2
        {
            continue;
        }
        if accepted
            .iter()
            .any(|(a, old)| overlaps(line.rect, a.rect) && !c.disjoint(old))
        {
            continue;
        }
        if lines.iter().any(|old| c.preserve(old, &line)) {
            continue;
        }
        lines.retain(|l| !c.competes(l));
        accepted.push((line, c));
    }
    let upright = accepted
        .iter()
        .filter_map(|(line, c)| {
            (matches!(c.map, Projection::Stacked(_))
                && c.axis.unit.0.abs() < 0.1
                && line.rect.height > line.rect.width * 3
                && quality(line) > 0.9)
                .then_some(line.rect)
        })
        .collect::<Vec<_>>();
    words::join(frame, lines, &upright);
    lines.extend(accepted.into_iter().map(|(line, _)| line));
    if !additional.is_empty() {
        tilt::resolve(lines, &candidates, additional);
    }
    if !graphics.is_empty() {
        lines.retain(|line| !symbols::explained(line, &graphics));
    }
    Ok(())
}
