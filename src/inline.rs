//! Route script changes at punctuation or a supported word gap. A repeated
//! delimiter can separate three spans. Preserve context for homogeneous rows.

use crate::{
    Frame, Line, Rect, Word,
    preprocess::{self, Prepared},
    script_router::{Classifier, Transition},
};

pub(crate) mod currency;

type Chunk = (Rect, Vec<Prepared>);

pub(crate) enum Join {
    Spans {
        rect: Rect,
        first: Rect,
        last: Rect,
        mark: Option<(char, Rect)>,
        space_before: bool,
    },
    MiddleDot {
        line: Rect,
        ink: Rect,
    },
}

#[derive(Clone, Copy)]
struct Cut {
    left: Rect,
    right: Rect,
    mark: Option<(char, Rect)>,
    predicted: Option<[usize; 2]>,
    correct_dot: bool,
    attached_right: bool,
    space_before: bool,
}

// Compare stroke geometry on the 24-pixel normalized ink band. Bounding
// boxes alone confuse slashes with narrow letters.
fn mark(cols: &[u32], clearance: usize) -> Option<(char, u32, u32)> {
    let mask = cols.iter().fold(0, |a, b| a | b);
    if mask == 0 {
        return None;
    }
    let top = mask.trailing_zeros();
    let bottom = 32 - mask.leading_zeros();
    let height = bottom - top;
    let width = cols.len() as u32;
    // A colon has two compact, roughly equal dots one above the other.
    // Requiring both dots to project to the same columns excludes a
    // broken vertical stem and most stacked accents.
    if (8..=21).contains(&height) && width <= 7 && (23..=43).contains(&(top + bottom)) {
        let start = mask >> top;
        let upper = start.trailing_ones();
        let lower = (mask << (32 - bottom)).leading_ones();
        if upper <= 7
            && lower <= 7
            && upper.abs_diff(lower) <= 2
            && height >= upper + lower + 2
            && upper + lower == mask.count_ones()
        {
            let top_dot = ((1 << upper) - 1) << top;
            let bottom_dot = ((1 << lower) - 1) << (bottom - lower);
            if cols
                .iter()
                .filter(|&&c| c & top_dot != 0 && c & bottom_dot != 0)
                .count()
                * 2
                >= cols.len()
            {
                return Some((':', top, bottom));
            }
        }
    }
    // A compact, solid mark. The row mask excludes equal signs and
    // short stacked dashes, including the operator before a quoted value.
    // A round bullet has no counter and an upright divider has no
    // serifs. Disconnected ink in one column is evidence of a letter
    // or a digit instead, even if its projection looks like a mark.
    let solid = || {
        cols.iter()
            .all(|&bits| bits.count_ones() + bits.leading_zeros() + bits.trailing_zeros() == 32)
    };
    // A long midline dash has one solid horizontal stroke. Exclude
    // underlines, minus signs in formulas and repeated dots.
    if (10..=34).contains(&width)
        && width >= 3 * height
        && height <= 5
        && (23..=43).contains(&(top + bottom))
        && clearance >= 4
        && solid()
        && cols.iter().fold(!0, |row, &bits| row & bits) != 0
    {
        return Some((if width >= 17 { '—' } else { '–' }, top, bottom));
    }
    if height <= 14
        && width <= 14
        && mask.count_ones() == height
        && width.abs_diff(height) <= 2
        && width * 2 >= height
        && height * 2 >= width
        && (24..=40).contains(&(top + bottom))
        && cols.iter().map(|mask| mask.count_ones()).sum::<u32>() * 5 >= width * height * 3
        && (height + width < 16 || solid())
    {
        let symbol = if height + width >= 16 { '•' } else { '·' };
        return Some((symbol, top, bottom));
    }
    if height >= 17 && width * 5 <= height + 2 && mask.count_ones() == height {
        let common = cols.iter().any(|&col| col.count_ones() * 5 >= height * 4);
        // An isolated entry stroke near the cap height of a one can
        // otherwise pass as a very narrow vertical divider.
        if common && solid() && cols.iter().all(|c| c.count_ones() * 4 >= height) {
            return Some(('|', top, bottom));
        }
    }
    if height < 12 || width * 4 > 3 * height || mask.count_ones() != height {
        return None;
    }
    // Measure the diagonal at the center of the stroke instead of its
    // outer extents. A thin slash can move by as little as three columns
    // from end to end. In a bold face, antialiasing can move a single row
    // in the opposite direction without changing the overall slope.
    let mut centers = [0i32; 32];
    let samples = &mut centers[..height as usize];
    for y in top..bottom {
        let bit = 1 << y;
        let lo = cols.iter().position(|v| v & bit != 0)?;
        let hi = cols.iter().rposition(|v| v & bit != 0)?;
        // An italic digit can resemble a slash. A heavy stroke
        // needs visible clearance proportional to its thickness.
        let width = hi - lo + 1;
        if width * 2 > 3 * clearance
            || width * 3 > height as usize
            || cols[lo..=hi].iter().any(|v| v & bit == 0)
        {
            return None;
        }
        samples[(y - top) as usize] = (lo + hi) as i32;
    }
    let h = height as usize;
    let edge = h / 4;
    let high = samples[..edge].iter().sum::<i32>();
    let low = samples[h - edge..].iter().sum::<i32>();
    let rise = high - low;
    // A hook in kana or cursive text starts vertically and then bends.
    // A slash must move to the left on both halves of a long stroke.
    let middle = samples[(h - edge) / 2..(h - edge) / 2 + edge]
        .iter()
        .sum::<i32>();
    if h >= 16 && (5 * (high - middle).min(middle - low) < rise) {
        return None;
    }
    let span = (edge * (h - edge)) as i32;
    if 5 * rise < span || 2 * rise > 3 * span {
        return None;
    }
    // The line through the means of both end bands should stay within
    // about two pixels of every row. Distances use half-pixel units.
    let slope_scale = 2 * span;
    for (i, &sample) in samples.iter().enumerate() {
        let expected = 2 * high * (h - edge) as i32 - rise * (2 * i as i32 + 1 - edge as i32);
        if (sample * slope_scale - expected).abs() > 4 * slope_scale {
            return None;
        }
    }
    Some(('/', top, bottom))
}

// In a bold face a middle dot can be larger than a regular bullet. Estimate
// stroke width from ink area per horizontal and vertical run, excluding the
// candidate itself. The apparent diameter includes antialiased edge pixels.
fn dot(row: &Prepared, cols: &[u32], start: usize, end: usize, gap: usize) -> (char, bool) {
    let mut runs = 0;
    let mut previous = 0;
    for (x, &mask) in cols.iter().enumerate() {
        let bits = if (start..end).contains(&x) { 0 } else { mask };
        runs += (bits & !previous).count_ones() + (bits & !(bits << 1)).count_ones();
        previous = bits;
    }
    let mass = |strip: &[f32]| strip.iter().map(|x| (x + 1.) * 0.5).sum::<f32>();
    let marker = row
        .data
        .chunks_exact(row.width)
        .map(|px| mass(&px[row.left + start - 1..row.left + end + 1]))
        .sum::<f32>();
    let stroke = (mass(&row.data) - marker) / runs.max(1) as f32;
    let diameter = (4. * marker / std::f32::consts::PI).sqrt();
    // Only overturn the small-dot interpretation with support from
    // both the stroke width and the surrounding blank space.
    if diameter > (2.75 + 1.25 * stroke).max(2.4 * stroke) && diameter * 2. > gap as f32 {
        ('•', false)
    } else {
        // An existing whole-line prediction is independent evidence.
        // Overwrite a recognized bullet only if a second estimate using
        // both absolute and stroke-relative diameters also favors a dot.
        let small = diameter * (1. + 0.8 / stroke.max(1.)) <= 5.6 + 0.18 * gap as f32;
        ('·', small)
    }
}

fn cut(rect: Rect, row: &Prepared, cue: Option<Transition>) -> Option<(Cut, Option<[Cut; 2]>)> {
    if row.ink_width < 60 || row.ink_width + row.left > row.width || row.width > 1024 {
        return None;
    }
    let mut bits = [0u32; 1024];
    let cols = &mut bits[..row.ink_width];
    for (y, pixels) in row.data.chunks_exact(row.width).enumerate() {
        for (c, &v) in cols.iter_mut().zip(&pixels[row.left..]) {
            *c |= u32::from(v > -0.5) << y;
        }
    }
    let mut end = 0;
    let mut best = None;
    let mut repeated = Vec::new();
    let mut strength = 0;
    let mut clearance = 0;
    let mut boundary = None;
    let (mut widest, mut runner_up, mut center) = (0, 0, 0);
    while end < cols.len() {
        let start = end + cols[end..].iter().take_while(|&&v| v == 0).count();
        let gap = start - end;
        if end > 0 && start < cols.len() {
            if let Some(hint) = cue
                && gap >= 5
                && end >= 32
                && start + 32 < cols.len()
            {
                let x = end + gap / 2;
                let distance = x.abs_diff(hint.x);
                let cost = distance + 4 * (12 - gap.min(12));
                if distance <= 48 && boundary.is_none_or(|(prev, _, _)| cost < prev) {
                    boundary = Some((cost, x, hint.pair));
                }
            }
            if gap > widest {
                runner_up = widest;
                widest = gap;
                center = end + gap / 2;
            } else {
                runner_up = runner_up.max(gap);
            }
        }
        end = start + cols[start..].iter().take_while(|&&v| v != 0).count();
        if start < 18 || end + 18 > cols.len() || gap == 0 || end - start > 34 {
            continue;
        }
        let after = cols[end..].iter().take_while(|&&v| v == 0).count();
        // Only a colon can sit closer than a small word gap on one
        // side, in which case a space must be visible on its other side.
        if after == 0 || (gap.min(after) < 3 && gap.max(after) < 7) {
            continue;
        }
        let Some((symbol, top, bottom)) = mark(&cols[start..end], gap.min(after)) else {
            continue;
        };
        // A two-digit time has balanced gaps around a colon. A kana
        // length mark can resemble a dash. Require a phrase on both sides
        // for either shape, except a colon clearly attached to its label.
        let spaced = symbol == ':' && gap.max(after) * 2 < 3 * gap.min(after);
        if (spaced || matches!(symbol, '–' | '—')) && (start < 48 || end + 48 > cols.len()) {
            continue;
        }
        let strength_here = if symbol == ':' {
            if gap.max(after) < 7 || (gap.min(after) < 5 && spaced) {
                continue;
            }
            gap.max(after) - 1
        } else {
            if gap.min(after) < 3
                || (symbol != '/' && (start < 24 || end + 24 > cols.len() || gap.min(after) < 4))
            {
                continue;
            }
            gap.min(after)
        };
        let (symbol, correct_dot) = if symbol == '·' {
            dot(row, cols, start, end, gap.max(after))
        } else {
            (symbol, false)
        };
        if symbol == '•' && gap.min(after) < 6 {
            continue;
        }
        if symbol == '/'
            && gap.min(after) == 3
            && (gap.max(after) < 5 || bottom - top < 14 || end - start > 9)
        {
            continue;
        }
        // A lowercase letter or a digit in a serial can resemble a
        // vertical bar. Require more than a lone glyph on each side
        // and a comparable word gap in both directions.
        if symbol == '|'
            && (start < 36
                || end + 36 > cols.len()
                || gap.min(after) < 6
                || gap.max(after) * 2 > gap.min(after) * 3)
        {
            continue;
        }
        // Even a four-column gap isolates a very small dot on the
        // normalized strip. Larger marks need more clearance.
        if symbol == '·' && gap.min(after) < 5 && (end - start > 4 || bottom - top > 4) {
            continue;
        }
        let ink = row.content;
        let x = |p: usize| ink.x + ((p * ink.width as usize + cols.len() / 2) / cols.len()) as u32;
        let y = |p: u32| ink.y + ((p.saturating_sub(4) * ink.height + 12) / 24).min(ink.height);
        let x1 = x(start - gap / 2);
        let x2 = x(end + after / 2);
        if x1 <= rect.x || x2 >= rect.right() {
            continue;
        }
        let marker = Rect::new(
            x(start),
            y(top),
            (x(end) - x(start)).max(1),
            (y(bottom) - y(top)).max(1),
        );
        let candidate = Cut {
            left: Rect::new(rect.x, rect.y, x1 - rect.x, rect.height),
            right: Rect::new(x2, rect.y, rect.right() - x2, rect.height),
            mark: Some((symbol, marker)),
            predicted: None,
            correct_dot,
            attached_right: symbol == ':' && gap > after,
            space_before: symbol != ':' || spaced,
        };
        if matches!(symbol, '·' | '/' | '|' | '•' | '–' | '—') && repeated.len() < 3 {
            repeated.push(candidate);
        }
        if strength_here > strength {
            best = Some(candidate);
            strength = strength_here;
            clearance = gap.max(after);
        }
    }
    // Wide, balanced spaces around a separator are common in monospaced
    // faces. A larger gap elsewhere still suggests disconnected controls.
    if widest >= 18 && (widest > 32 || widest > clearance || 2 * widest > 3 * strength) {
        return None;
    }
    if best.is_none() {
        let predicted =
            if widest >= 7 && runner_up * 2 <= widest && center >= 40 && center + 40 < cols.len() {
                None
            } else {
                let (_, x, pair) = boundary?;
                center = x;
                Some(pair)
            };
        let middle = row.content.x
            + ((center * row.content.width as usize + cols.len() / 2) / cols.len()) as u32;
        if middle > rect.x && middle < rect.right() {
            best = Some(Cut {
                left: Rect::new(rect.x, rect.y, middle - rect.x, rect.height),
                right: Rect::new(middle, rect.y, rect.right() - middle, rect.height),
                mark: None,
                predicted,
                correct_dot: false,
                attached_right: false,
                space_before: true,
            });
        }
    }
    let repeated = match repeated.as_slice() {
        [a, b] if a.mark?.0 == b.mark?.0 && b.left.right() > a.right.x + rect.height => {
            Some([*a, *b])
        }
        _ => None,
    };
    Some((best?, repeated))
}

// A bitmap has no paragraph-direction flag. In a vertical stack of
// naturally aligned labels, repeated starts suggest the reading edge.
// Equal-width rows and centered rows cannot disambiguate the order.
fn right_aligned(line: Rect, neighbors: &[Rect], frame_width: u32) -> bool {
    let tolerance = (line.height / 3).max(2);
    let mut left = 0;
    let mut right = 0;
    let mut centered = 0;
    for &other in neighbors {
        if line.y.abs_diff(other.y) < line.height
            || other.height > 2 * line.height
            || line.height > 2 * other.height
            || line.width.abs_diff(other.width) <= 2 * tolerance
        {
            continue;
        }
        let x1 = line.x.abs_diff(other.x);
        let x2 = line.right().abs_diff(other.right());
        let delta = (line.x + line.right()).abs_diff(other.x + other.right());
        left += usize::from(x1 <= tolerance);
        right += usize::from(x2 <= tolerance);
        centered += usize::from(delta <= 2 * tolerance);
    }
    if right > left + centered {
        return true;
    }
    // A single right-justified item may occur among many left-justified
    // siblings. Infer the full column only when its outer edge is visible
    // near the viewport and a cluster of siblings establishes the inset.
    let h = line.height;
    if left > 1 || centered > 1 || frame_width.saturating_sub(line.right()) > 4 * h {
        return false;
    }
    let mut anchors = Vec::new();
    for &other in neighbors {
        let d = line.y.abs_diff(other.y);
        if d < h
            || d > 18 * h
            || other.height > 2 * h
            || h > 2 * other.height
            || other.x + h >= line.x
            || other.right() > line.right() + tolerance
            || other.right() + 12 * h < line.x
            || line.x - other.x > 24 * h
        {
            continue;
        }
        anchors.push(other.x);
    }
    anchors.sort_unstable();
    anchors.windows(3).any(|x| x[2] - x[0] <= h / 2)
}

pub(crate) fn split(
    frame: Frame<'_>,
    regions: &[Rect],
    chunks: &mut Vec<Chunk>,
    readers: &mut Vec<usize>,
    classifier: &mut Classifier,
) -> Vec<Join> {
    // Classify four pairs at a time to match the router's eight-strip
    // batch and bound temporary image storage. Appended spans cannot
    // themselves be split.
    let parents: Vec<_> = chunks.iter().map(|(r, _)| *r).collect();
    // Explicit separators are stronger evidence than blank word gaps.
    // Probe these first, even on dense pages, so ordinary spaces near
    // the top cannot exhaust the budget for later slash-separated rows.
    let mut marks = Vec::new();
    let mut spaces = Vec::new();
    let mut triples = Vec::new();
    for (i, (rect, windows)) in chunks.iter().enumerate() {
        let [row] = windows.as_slice() else { continue };
        let Some((cut, repeated)) = cut(*rect, row, classifier.transition(i)) else {
            continue;
        };
        // The quoted-string planner has the literal's actual boundaries.
        // Never bisect a quoted value on a predicted word gap.
        if cut.predicted.is_some() && crate::quoted::span(row).is_some() {
            continue;
        }
        if parents
            .iter()
            .enumerate()
            .any(|(j, outer)| i != j && outer.intersection(*rect) == Some(*rect))
        {
            continue;
        }
        if let Some(pair) = repeated {
            triples.push((i, cut, pair));
        } else if cut.mark.is_some() {
            marks.push((i, cut));
        } else {
            spaces.push((i, cut));
        }
    }
    let budget = 32_usize.saturating_sub(marks.len() + triples.len());
    let mut joins = Vec::new();
    for (i, cut, pair) in triples {
        let rect = chunks[i].0;
        let rtl = right_aligned(rect, regions, frame.width);
        if let Some(result) = triple(frame, rect, pair, classifier, rtl) {
            let Triple {
                parts,
                classes,
                steps,
            } = result;
            let [first, second, third] = parts;
            chunks[i] = first;
            readers[i] = classes[0];
            chunks.extend([second, third]);
            readers.extend_from_slice(&classes[1..]);
            joins.extend(steps);
        } else {
            marks.push((i, cut));
        }
    }
    let mut candidates = Vec::new();
    for (i, cut) in marks.into_iter().chain(spaces.into_iter().take(budget)) {
        let left = preprocess::prepare_parts(frame, cut.left, false);
        let right = preprocess::prepare_parts(frame, cut.right, false);
        if left.len() == 1 && right.len() == 1 {
            candidates.push((i, cut, left, right));
        }
        if candidates.len() == 4 {
            route(
                std::mem::take(&mut candidates),
                chunks,
                readers,
                classifier,
                regions,
                frame.width,
                &mut joins,
            );
        }
    }
    if !candidates.is_empty() {
        route(
            candidates,
            chunks,
            readers,
            classifier,
            regions,
            frame.width,
            &mut joins,
        );
    }
    joins
}

struct Triple {
    parts: [Chunk; 3],
    classes: [usize; 3],
    steps: [Join; 2],
}

// A translation strip can have two copies of the same isolated delimiter.
// Classify its three spans directly instead of routing a remaining bilingual
// half through one reader. Keep the ordinary path when evidence is weak.
fn triple(
    frame: Frame<'_>,
    rect: Rect,
    [a, b]: [Cut; 2],
    classifier: &mut Classifier,
    rtl: bool,
) -> Option<Triple> {
    let middle = Rect::new(a.right.x, rect.y, b.left.right() - a.right.x, rect.height);
    let boxes = [a.left, middle, b.right];
    let parts = boxes.map(|r| (r, preprocess::prepare_parts(frame, r, false)));
    if parts
        .iter()
        .any(|(_, strips)| strips.len() != 1 || strips[0].ink_width < 24)
    {
        return None;
    }
    let probes = parts.each_ref().map(|(_, strips)| &strips[0]);
    let votes = classifier.classify_with_margin(&probes);
    let classes = std::array::from_fn(|i| votes[i].0);
    if votes.iter().any(|(_, margin)| *margin < 3.) || classes.iter().all(|&id| id == classes[0]) {
        return None;
    }
    let is_rtl = classes.map(|class| matches!(class, 3 | 7));
    let mut order = if rtl { [2usize, 1, 0] } else { [0, 1, 2] };
    // Opposite-direction phrases on the same side of an RTL title keep
    // their internal order, independent of the direction of the title.
    for run in order.chunk_by_mut(|&l, &r| is_rtl[l] == is_rtl[r]) {
        if is_rtl[run[0]] != rtl {
            run.reverse();
        }
    }
    let [first, next, last] = order.map(|i| {
        if classes[i] == 0 {
            probes[i].content
        } else {
            boxes[i]
        }
    });
    let start = first.x.min(next.x);
    let interim = Rect::new(
        start,
        rect.y,
        first.right().max(next.right()) - start,
        rect.height,
    );
    let mut marks = [a.mark, b.mark];
    if order[0] > order[2] {
        marks.reverse();
    }
    let steps = [
        Join::Spans {
            rect: interim,
            first,
            last: next,
            mark: marks[0],
            space_before: true,
        },
        Join::Spans {
            rect,
            first: interim,
            last,
            mark: marks[1],
            space_before: true,
        },
    ];
    Some(Triple {
        parts,
        classes,
        steps,
    })
}

fn route(
    candidates: Vec<(usize, Cut, Vec<Prepared>, Vec<Prepared>)>,
    chunks: &mut Vec<Chunk>,
    readers: &mut Vec<usize>,
    classifier: &mut Classifier,
    regions: &[Rect],
    frame_width: u32,
    joins: &mut Vec<Join>,
) {
    let probes: Vec<_> = candidates
        .iter()
        .flat_map(|(_, _, l, r)| [&l[0], &r[0]])
        .collect();
    let routes = classifier.classify_with_margin(&probes);
    for ((i, cut, left, right), pair) in candidates.into_iter().zip(routes.as_chunks::<2>().0) {
        let confidence = pair[0].1.min(pair[1].1);
        let pair = [pair[0].0, pair[1].0];
        let length = left[0].ink_width.min(right[0].ink_width);
        // An ordinary word boundary has much weaker geometric support
        // than punctuation. Both high-resolution crops must confirm the
        // coarse script transition before replacing the whole-line read.
        if cut.predicted.is_some_and(|expected| expected != pair) {
            continue;
        }
        if cut.mark.is_none() && (confidence < 5.0 || length < 40) {
            continue;
        }
        if cut.space_before && matches!(cut.mark, Some((':' | '–' | '—', _))) && confidence < 3.
        {
            continue;
        }
        if pair[0] == pair[1] {
            // The embedded reader can confuse a middle dot with a large
            // bullet. Keep the whole strip and use the measured ink size.
            let line = chunks[i].1[0].content;
            if readers[i] == 0
                && pair[0] == 0
                && length >= 36
                && cut.correct_dot
                && let Some(('·', ink)) = cut.mark
                && ink.width.max(ink.height) * 3 <= line.height + 1
            {
                joins.push(Join::MiddleDot { line, ink });
            }
            continue;
        }
        // Sokol returns the tight ink rectangle, external readers keep the crop.
        let mut first = if pair[0] == 0 {
            left[0].content
        } else {
            cut.left
        };
        let mut last = if pair[1] == 0 {
            right[0].content
        } else {
            cut.right
        };
        // Arabic and Hebrew run right-to-left. When just one span
        // does, preserve visual order unless alignment suggests RTL.
        let [a, b] = pair.map(|i| matches!(i, 3 | 7));
        // The narrow side of a colon is attached to the preceding
        // text, also when the first span reads right to left.
        let reverse = if a == b {
            a
        } else if !cut.space_before {
            cut.attached_right
        } else {
            right_aligned(chunks[i].0, regions, frame_width)
        };
        if reverse {
            std::mem::swap(&mut first, &mut last);
        }
        joins.push(Join::Spans {
            rect: chunks[i].0,
            first,
            last,
            mark: cut.mark,
            space_before: cut.space_before,
        });
        chunks[i] = (cut.left, left);
        readers[i] = pair[0];
        chunks.push((cut.right, right));
        readers.push(pair[1]);
    }
}

pub(crate) fn rejoin(lines: &mut Vec<Line>, start: usize, joins: &[Join]) {
    for join in joins {
        let find = |target| lines[start..].iter().position(|l| l.rect == target);
        let (rect, first, last, mark, space_before) = match *join {
            Join::MiddleDot { line, ink } => {
                if let Some(i) = find(line) {
                    let line = &mut lines[start + i];
                    if let Some(word) = line
                        .words
                        .iter_mut()
                        .find(|word| word.text == "•" && word.rect.intersection(ink).is_some())
                        && line.text.matches('•').count() == 1
                    {
                        word.text = "·".to_owned();
                        line.text = line.text.replace('•', "·");
                    }
                }
                continue;
            }
            Join::Spans {
                rect,
                first,
                last,
                mark,
                space_before,
            } => (rect, first, last, mark, space_before),
        };
        let (Some(first), Some(last)) = (find(first), find(last)) else {
            // A reader may decline one side. Keep any text it did read
            // attached to the original crop of that side.
            continue;
        };
        let mut first = first + start;
        let last = last + start;
        if first == last {
            continue;
        }
        if first == lines.len() - 1 {
            first = last;
        }
        let right = lines.swap_remove(last);
        let line = &mut lines[first];
        line.rect = rect;
        line.confidence = line.confidence.min(right.confidence);
        line.weakest = line.weakest.min(right.weakest);
        if space_before {
            line.text.push(' ');
        }
        if let Some((symbol, rect)) = mark {
            line.text.push(symbol);
            line.text.push(' ');
            line.words.push(Word {
                text: symbol.to_string(),
                rect,
                confidence: line.confidence,
            });
        }
        line.text.push_str(&right.text);
        line.words.extend(right.words);
    }
}

pub(crate) fn numeric_candidate(line: &Line, joins: &[Join]) -> bool {
    !joins.is_empty()
        && line
            .text
            .bytes()
            .filter(u8::is_ascii_digit)
            .nth(1)
            .is_some()
        && joins
            .iter()
            .any(|join| matches!(join, Join::Spans {rect, mark: Some(_), ..} if *rect == line.rect))
}

// Repeated narrow digit strokes can be mistaken for a script change near
// punctuation. An unsplit numeric reading must preserve existing digit runs
// and separators, even if a right-to-left fragment switched their order.
pub(crate) fn numeric_reading(split: &str, whole: &str) -> bool {
    if !whole
        .bytes()
        .all(|b| b.is_ascii_digit() || b.is_ascii_punctuation())
        || split.chars().filter(|c| c.is_alphanumeric()).count()
            != whole.bytes().filter(u8::is_ascii_digit).count()
        || split.chars().any(|c| c.is_numeric() && !c.is_ascii_digit())
        || !whole.bytes().any(|b| b.is_ascii_punctuation())
        || whole
            .bytes()
            .filter(u8::is_ascii_punctuation)
            .ne(split.bytes().filter(u8::is_ascii_punctuation))
    {
        return false;
    }
    let mut agreed = 0;
    for run in split
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
    {
        if !whole.contains(run) {
            return false;
        }
        agreed += run.len();
    }
    agreed >= 2 && 2 * agreed >= whole.bytes().filter(u8::is_ascii_digit).count()
}
