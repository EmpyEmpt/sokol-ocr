//! Recover detached strokes and punctuation before final line grouping.
use super::graphics::different_surfaces;
use super::{Bounds, MAX_HEIGHT, Rect, Span, Surface, charge, distance, horizontal_mark, pixel};

// Rectangle overlap alone misses an accent above a letter or a delimiter
// with spaces on both sides. Match to an unmodified snapshot so a sequence
// of isolated marks cannot indefinitely expand the search region.
pub(super) fn attach(parts: &mut Vec<Span>, budget: &mut usize) -> Result<(), String> {
    let mut lines: Vec<_> = parts
        .iter()
        .enumerate()
        .filter(|(_, s)| s.strong() || s.connected())
        .map(|(i, s)| (i, s.b, s.connected()))
        .collect();
    lines.sort_unstable_by_key(|&(_, a, _)| a.top);
    for i in 0..parts.len() {
        let mark = parts[i];
        let b = mark.b;
        // A stack of dashes is often a list or menu icon. Equal x spans
        // are adjacent after the horizontal sweep.
        let dash = horizontal_mark(mark)
            && !parts[i.saturating_sub(1)..(i + 2).min(parts.len())]
                .iter()
                .any(|other| {
                    other.b.left == b.left
                        && other.b.right == b.right
                        && other.b.top != b.top
                        && other.b.top.abs_diff(b.top) < b.width()
                });
        if mark.strong() && b.width() > 2 * b.height() && (b.width() > 32 || b.height() > 14) {
            continue;
        }
        let mut best = u32::MAX;
        let mut target = None;
        let mut left = None;
        let mut right = None;
        let start = lines.partition_point(|&(_, a, _)| a.top + MAX_HEIGHT * 5 / 4 < b.top);
        let end = lines.partition_point(|&(_, a, _)| a.top <= b.bottom + MAX_HEIGHT / 4);
        charge(budget, end - start)?;
        for &(j, a, connected) in &lines[start..end] {
            let h = a.height();
            // Dot clusters on both sides of the Arabic baseline can
            // span most of the height of a shallow connected body.
            if connected
                && b.left + 1 >= a.left
                && b.right <= a.right + 1
                && b.width() <= 2 * h
                && b.width() * 2 < a.width()
                && b.height() <= h
                && (b.bottom <= a.top || b.top >= a.bottom)
                && b.bottom <= a.bottom + h + h / 3
                && b.top + h + h / 3 >= a.top
            {
                let score = b
                    .top
                    .saturating_sub(a.bottom)
                    .max(a.top.saturating_sub(b.bottom));
                if score < best {
                    best = score;
                    target = Some(j);
                }
                continue;
            }
            // Stacked vowels, dots and accents can form an entire small
            // component outside the x-height. Its stroke cluster must
            // lie over or under a longer body, not beside the word.
            if (9..=64).contains(&h)
                && parts[j].ink * 8 >= a.width() * h
                && a.width() >= 2 * h
                && b.left + 1 >= a.left
                && b.right <= a.right + 1
                && (2..=h).contains(&b.width())
                && b.width() * 3 <= a.width()
                && b.height() * 3 <= h * 2
                && b.height() * 5 >= b.width()
                && b.height() >= 2
                && mark.count <= 3
                && (b.bottom <= a.top && a.top - b.bottom <= (h / 6).max(2)
                    || b.top >= a.bottom && b.bottom - a.bottom <= h / 2)
            {
                let score = b
                    .top
                    .saturating_sub(a.bottom)
                    .max(a.top.saturating_sub(b.bottom));
                if score < best {
                    best = score;
                    target = Some(j);
                }
                continue;
            }
            if mark.strong() && b.width() > 2 * b.height() {
                continue;
            }
            if b.height() * 2 > h || (b.width() * 10 > h * 11 && (!dash || b.width() * 2 > h * 3)) {
                continue;
            }
            let x = b
                .left
                .saturating_sub(a.right)
                .max(a.left.saturating_sub(b.right));
            let y = b
                .top
                .saturating_sub(a.bottom)
                .max(a.top.saturating_sub(b.bottom));
            // The neighboring digits may already have joined across a
            // decimal comma. Preserve its tail to the same depth as a
            // trailing comma, but only inside the word at the baseline.
            let comma = mark.count == 1
                && b.width() * 3 <= h
                && b.height() > b.width()
                && b.left > a.left
                && b.right < a.right
                && b.top >= a.top + h / 2
                && b.top < a.bottom;
            let descent = if comma { h.div_ceil(3) } else { h / 4 };
            if b.top + h / 2 < a.top || b.bottom > a.bottom + descent {
                continue;
            }
            if x * 4 > h * 7 || y * 4 > h || (y > 0 && x > 0) {
                continue;
            }
            if mark.strong() && (x > 0 || b.bottom > a.top + h / 3) {
                continue;
            }
            if b.right <= a.left && right.is_none_or(|(d, _)| x < d) {
                right = Some((x, j));
            }
            if b.left >= a.right && left.is_none_or(|(d, _)| x < d) {
                left = Some((x, j));
            }
            let score = x + y * 2;
            if score < best {
                best = score;
                target = Some(j);
            }
        }
        if let Some(j) = target {
            if let (Some((dl, l)), Some((dr, r))) = (left, right) {
                let h = parts[l].b.height().min(parts[r].b.height());
                if dl.abs_diff(dr) * 2 <= h && b.width() * 2 < h && b.height() * 2 < h {
                    parts[l].b.extend(b);
                    parts[r].b.extend(b);
                }
            } else if best * 2 > parts[j].b.height() {
                // A leading diff or list marker can have a full space
                // after it. Require alignment with the middle of the row.
                let body = parts[j].b;
                if !dash
                    || b.width() * 2 < body.height()
                    || best * 5 > body.height() * 6
                    || (b.top + b.bottom).abs_diff(body.top + body.bottom) * 2 > body.height()
                {
                    continue;
                }
            }
            if parts[j].connected()
                && b.left >= parts[j].b.left
                && b.right <= parts[j].b.right
                && (b.bottom <= parts[j].b.top || b.top >= parts[j].b.bottom)
            {
                parts[j].add(mark);
            } else {
                parts[j].b.extend(b);
            }
            parts[i].count = 0;
        }
    }
    parts.retain(|s| s.count > 0);
    Ok(())
}

// A short expression can consist entirely of isolated glyphs: "x = 0".
// The equal sign may be two stacked strokes or one contour at 1x.
// Confirm it by matching two operands on the same baseline with similar
// spacing before admitting any of the three as text on their own.
pub(super) fn assignments(
    frame: impl Surface,
    parts: &mut Vec<Span>,
    budget: &mut usize,
) -> Result<(), String> {
    for i in 0..parts.len() {
        let op = parts[i];
        let b = op.b;
        let w = b.width();
        if op.count != 1 || !(4..=36).contains(&w) || b.height() >= w {
            continue;
        }
        let mut sign = op;
        let mut lower = None;
        if horizontal_mark(op) {
            for (j, &p) in parts.iter().enumerate().skip(i + 1) {
                let a = p.b;
                if a.left > b.left + 1 {
                    break;
                }
                charge(budget, 1)?;
                if horizontal_mark(p)
                    && a.right.abs_diff(b.right) <= 1
                    && a.top > b.bottom
                    && a.bottom - b.top <= w
                    && b.height().abs_diff(a.height()) <= 1
                {
                    sign.add(p);
                    lower = Some(j);
                    break;
                }
            }
        }
        let h = sign.b.height();
        if 3 * h < w || h > w || sign.runs > 2 * h {
            continue;
        }
        if lower.is_none() {
            if h > 9 || op.ink * 4 < 3 * w * h {
                continue;
            }
            let x = b.left + w / 2;
            let bg = pixel(frame, x, b.top - 1);
            let mut last = false;
            let mut n = 0;
            for y in b.top..b.bottom {
                let on = distance(bg, pixel(frame, x, y)) >= 60;
                n += usize::from(on && !last);
                last = on;
            }
            if n != 2 {
                continue;
            }
        }
        let mid = sign.b.top + sign.b.bottom;
        let start = parts.partition_point(|p| p.b.left + 12 * w < b.left);
        let end = parts.partition_point(|p| p.b.left <= b.right + 2 * w);
        charge(budget, end - start)?;
        let mut left = None;
        let mut right = None;
        for (j, &p) in parts.iter().enumerate().take(end).skip(start) {
            let a = p.b;
            if p.count == 0
                || a.height() * 2 < w
                || a.height() > 3 * w
                || a.width() * 3 < w
                || (a.top + a.bottom).abs_diff(mid) > w
                || p.ink < 3 * a.width()
            {
                continue;
            }
            if a.right <= b.left {
                let d = b.left - a.right;
                if d <= 2 * w && left.is_none_or(|(gap, _)| d < gap) {
                    left = Some((d, j));
                }
            } else if a.left >= b.right {
                right = Some((a.left - b.right, j));
                break;
            }
        }
        if let (Some((dl, l)), Some((dr, r))) = (left, right) {
            let a = parts[l].b;
            let c = parts[r].b;
            if c.width() > 3 * w
                || dl.abs_diff(dr) * 2 > w + 2
                || dl + dr < w / 2
                || a.bottom.abs_diff(c.bottom) * 2 > w + 2
                || different_surfaces(frame, a, sign.b)
                || different_surfaces(frame, sign.b, c)
            {
                continue;
            }
            let operand = parts[r];
            parts[l].add(sign);
            parts[l].add(operand);
            parts[l].has_word = true;
            parts[i].count = 0;
            parts[r].count = 0;
            if let Some(j) = lower {
                parts[j].count = 0;
            }
        }
    }
    parts.retain(|p| p.count > 0);
    Ok(())
}

// In a Hangul syllable or a Han character, two full-width pieces may
// stack vertically. Rebuild the block before the horizontal sweep pairs
// each piece with the corresponding half of the next character.
pub(super) fn stacks(parts: &mut Vec<Span>, budget: &mut usize) -> Result<(), String> {
    parts.sort_unstable_by_key(|s| s.b.left);
    for i in 0..parts.len() {
        let a = parts[i].b;
        let w = a.width();
        if parts[i].count == 0
            || !(6..=60).contains(&w)
            || a.height() < 3
            || a.height() * 8 > w * 7
            || a.height() * 4 < w
        {
            continue;
        }
        for j in i + 1..parts.len() {
            let b = parts[j].b;
            if (b.left - a.left) * 5 > w {
                break;
            }
            charge(budget, 1)?;
            if parts[j].count == 0
                || a.right.abs_diff(b.right) * 5 > w
                || b.height() < 3
                || b.height() * 8 > b.width() * 7
                || b.height() * 4 < b.width()
            {
                continue;
            }
            let (top, bot) = if a.top < b.top { (a, b) } else { (b, a) };
            let h = bot.bottom - top.top;
            if top.bottom <= bot.top
                && (bot.top - top.bottom) * 5 <= w
                // Two adjacent lines of a connected script can produce
                // nearly identical word boxes. Enforce a narrow internal
                // gap before using them as two parts of one glyph.
                && bot.top - top.bottom <= (top.height().min(bot.height()) / 4).max(2)
                && 10 * h >= 9 * w
                && 5 * h <= 7 * w
                && (parts[i].ink + parts[j].ink) * 3 >= w * h
            {
                let next = parts[j];
                parts[i].add(next);
                parts[j].count = 0;
                break;
            }
        }
    }
    parts.retain(|p| p.count > 0);
    Ok(())
}

// The leading sign on a numeric change has a bar through its center
// and may also have an upright. A digit has ink outside that cross.
fn signed_ink(frame: impl Surface, b: Bounds) -> Option<([u8; 4], u8)> {
    let h = b.height();
    let w = (h * 3).div_ceil(5);
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let mut cross = 0;
    let mut outside = 0;
    for y in 0..h {
        let mut count = 0;
        for x in 0..w {
            let p = pixel(frame, b.left + x, b.top + y);
            if distance(bg, p) < 38 {
                continue;
            }
            count += 1;
            if (y * 3 < h || y * 3 >= 2 * h) && (x * 4 < w || x * 4 >= 3 * w) {
                outside += 1;
            }
        }
        if y * 3 >= h && y * 4 <= 3 * h {
            cross = cross.max(count);
        }
    }
    if cross * 4 < 3 * w || outside * 6 > h {
        return None;
    }
    // The thin horizontal stroke may only cover fractions of pixels.
    // Use the taller strokes behind it to estimate foreground color.
    let mut best = 0;
    let mut color = bg;
    for x in b.left + w..b.right {
        for y in b.top..b.bottom {
            let p = pixel(frame, x, y);
            let d = distance(bg, p);
            if d > best {
                best = d;
                color = p;
            }
        }
    }
    (best >= 56).then_some((color, best / 4))
}

// A chart can set a signed change a few spaces after a value.
// Require a common baseline, fill, and ink color so the sign can
// bridge the gap without merging nearby unrelated table columns.
pub(super) fn signed_changes(
    frame: impl Surface,
    parts: &mut Vec<Span>,
    budget: &mut usize,
) -> Result<Vec<Rect>, String> {
    let mut measurements = Vec::new();

    for i in 0..parts.len() {
        let b = parts[i].b;
        let h = b.height();
        if !(7..=52).contains(&h)
            || b.width() * 3 < h * 4
            || b.width() > h * 3
            || parts[i].count == 0
        {
            continue;
        }
        let start = parts.partition_point(|p| p.b.top + h / 4 < b.top);
        let end = parts.partition_point(|p| p.b.top <= b.top + h / 4);
        charge(budget, end - start)?;
        let mut left = None;
        let mut suffix = None;
        for (j, p) in parts.iter().enumerate().take(end).skip(start) {
            let a = p.b;
            if p.count == 0
                || a.right >= b.left
                || a.bottom.abs_diff(b.bottom) > h / 4
                || a.height().abs_diff(h) * 4 > h
            {
                continue;
            }
            let dx = b.left - a.right;
            if dx * 2 < 3 * h || dx > 5 * h {
                continue;
            }
            if a.width() * 2 >= 3 * h && a.width() <= 8 * h && left.is_none_or(|(gap, _)| dx < gap)
            {
                left = Some((dx, j));
            }
            if a.width() * 2 >= h
                && a.width() * 3 <= 4 * h
                && suffix.is_none_or(|(gap, _)| dx < gap)
            {
                suffix = Some((dx, j));
            }
        }
        let Some((_, j)) = left else {
            continue;
        };
        let mut bounds = parts[j].b;
        let unit = suffix.filter(|&(_, k)| {
            parts[k].b.left >= bounds.right && parts[k].b.left - bounds.right <= h + h / 4
        });
        let last = unit.map_or(bounds, |(_, k)| parts[k].b);
        if b.left - last.right > 3 * h
            || different_surfaces(frame, last, b)
            || !parts[j].label(frame)
        {
            continue;
        }
        let Some((fg, tolerance)) = signed_ink(frame, b) else {
            continue;
        };
        if !(last.left.max(last.right.saturating_sub(h))..last.right)
            .any(|x| (last.top..last.bottom).any(|y| distance(fg, pixel(frame, x, y)) <= tolerance))
        {
            continue;
        }
        if let Some((_, k)) = unit {
            bounds.extend(parts[k].b);
            parts[k].count = 0;
        }
        bounds.extend(b);
        measurements.push(bounds.rect());
        parts[j].count = 0;
        parts[i].count = 0;
    }
    parts.retain(|p| p.count > 0);
    Ok(measurements)
}
