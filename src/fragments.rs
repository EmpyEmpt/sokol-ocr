//! Optional repair of a horizontal label split into adjacent OCR lines.

use crate::{Frame, Line, Rect, language};

struct Pair {
    left: usize,
    right: usize,
    gap: u64,
    height: u64,
    spaced: bool,
}

fn bounds(a: Rect, b: Rect) -> Rect {
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    Rect::new(
        x,
        y,
        a.right().max(b.right()) - x,
        a.bottom().max(b.bottom()) - y,
    )
}

fn lexical(line: &Line) -> bool {
    if line.confidence < 0.90 || line.text.chars().take(3).count() < 3 {
        return false;
    }
    // Never infer logical order for bidirectional strings or glue numeric
    // values, operators or key labels into a neighboring field.
    let mut letters = false;
    for c in line.text.chars() {
        if c.is_numeric()
            || c.is_control()
            || matches!(c, '<' | '=' | '>' | '{' | '}'
            | '\u{0590}'..='\u{08ff}' | '\u{200e}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
            | '\u{fb1d}'..='\u{fdff}' | '\u{fe70}'..='\u{feff}')
        {
            return false;
        }
        letters |= c.is_alphabetic();
    }
    letters
}

/// A divider or a change of tab color reaches outside both sets of glyphs.
/// Inspect the entire combined line. Require a consistent change
/// above, through and below the text to distinguish it from a letter stroke.
fn separated(frame: Frame<'_>, a: Rect, b: Rect) -> bool {
    if a.right() > frame.width
        || b.right() > frame.width
        || a.bottom() > frame.height
        || b.bottom() > frame.height
    {
        return true;
    }
    let top = a.y.min(b.y);
    let bottom = a.bottom().max(b.bottom());
    let margin = ((bottom - top) / 5).clamp(1, 4);
    let rows = [
        top.saturating_sub(margin),
        top + (bottom - top) / 2,
        bottom.saturating_add(margin - 1).min(frame.height - 1),
    ];
    let pixel = |x: u32, y: u32, c: usize| {
        let start = y as usize * frame.stride + x as usize * 4;
        i16::from(frame.pixels[start + c])
    };
    let has_step = |x: u32, end: u32| {
        (0..3).any(|c| {
            let delta = rows.map(|y| pixel(x, y, c) - pixel(end, y, c));
            delta.iter().all(|&d| d >= 10) || delta.iter().all(|&d| d <= -10)
        })
    };
    let start = a.x;
    let end = b.right() - 1;
    (start..end).any(|x| has_step(x, x + 1))
}

fn compatible(a: Rect, b: Rect, gap: u64, h: u64) -> bool {
    let small = u64::from(a.height.min(b.height));
    let overlap = u64::from(a.bottom().min(b.bottom()).saturating_sub(a.y.max(b.y)));
    let center = |r: Rect| 2 * u64::from(r.y) + u64::from(r.height);
    2 * gap <= h
        && 2 * small >= h
        && small > 0
        && 5 * overlap >= 4 * small
        && 5 * center(a).abs_diff(center(b)) <= 3 * h
        && 10 * u64::from(a.width) >= 11 * u64::from(a.height)
        && 10 * u64::from(b.width) >= 11 * u64::from(b.height)
}

fn combine(left: &mut Line, mut right: Line, spaced: bool) {
    if spaced {
        left.text.push(' ');
    } else if let Some(last) = left.words.last_mut()
        && !right.words.is_empty()
    {
        let first = right.words.remove(0);
        last.text.push_str(&first.text);
        last.rect = bounds(last.rect, first.rect);
        last.confidence = last.confidence.min(first.confidence);
    }
    left.text.push_str(&right.text);
    left.words.append(&mut right.words);
    left.rect = bounds(left.rect, right.rect);
    left.confidence = left.confidence.min(right.confidence);
    left.weakest = left.weakest.min(right.weakest);
}

/// Join close high-confidence text fragments on a common baseline.
/// Returns the number of joined pairs. Run before language tagging.
/// Pass the same frame used by the reader. Very close controls without a
/// visible divider can still be mistaken for fragments of one label.
pub fn join_fragments(frame: Frame<'_>, lines: &mut Vec<Line>) -> usize {
    if lines.len() < 2 || frame.validate().is_err() {
        return 0;
    }
    let mut by_x: Vec<_> = (0..lines.len()).collect();
    by_x.sort_unstable_by_key(|&i| (lines[i].rect.x, i));
    let mut pairs = Vec::new();
    // Crowded graphics can contain thousands of regions in the same
    // column. Abandon correction before it exceeds the linear work budget.
    let mut budget = 128usize.saturating_mul(lines.len());
    for (pos, &left) in by_x.iter().enumerate() {
        let a = lines[left].rect;
        let start = by_x[pos + 1..].partition_point(|&i| lines[i].rect.x < a.right());
        for &right in &by_x[pos + 1 + start..] {
            let b = lines[right].rect;
            let gap = u64::from(b.x - a.right());
            if gap > u64::from(a.height) {
                break;
            }
            if budget == 0 {
                return 0;
            }
            budget -= 1;
            let h = u64::from(a.height.max(b.height));
            if !compatible(a, b, gap, h) || !lexical(&lines[left]) || !lexical(&lines[right]) {
                continue;
            }
            let script = language::detect(&lines[left].text).script;
            if !matches!(
                script,
                "Latn" | "Cyrl" | "Hans" | "Jpan" | "Kore" | "Deva" | "Beng" | "Thai"
            ) || script != language::detect(&lines[right].text).script
            {
                continue;
            }
            // A repeated edge is evidence of a separate right-hand column.
            let tolerance = (3 * h / 20) as u32;
            let first = by_x.partition_point(|&i| lines[i].rect.x < b.x.saturating_sub(tolerance));
            let mut aligned = 0;
            for &idx in &by_x[first..] {
                let r = lines[idx].rect;
                if r.x > b.x.saturating_add(tolerance) {
                    break;
                }
                if budget == 0 {
                    return 0;
                }
                budget -= 1;
                if u64::from(r.y.abs_diff(b.y)) > h {
                    aligned += 1;
                    if aligned >= 3 {
                        break;
                    }
                }
            }
            // Bound pixel work when one box has many near candidates.
            let span = (b.right() - a.x) as usize;
            if aligned >= 3 || span > budget.saturating_mul(16) {
                continue;
            }
            budget -= span / 16;
            if separated(frame, a, b) {
                continue;
            }
            let spaced = gap * 25 > h * 4 && !matches!(script, "Thai" | "Jpan" | "Hans");
            pairs.push(Pair {
                left,
                right,
                gap,
                height: h,
                spaced,
            });
        }
    }
    if pairs.is_empty() {
        return 0;
    }
    // Consume a line only once. Preserve all unaffected reading order.
    pairs.sort_by_key(|p| (p.gap * 1_000 / p.height, p.left, p.right));
    let mut consumed = vec![false; lines.len()];
    let mut removed = vec![false; lines.len()];
    let mut count = 0;
    for p in pairs {
        if consumed[p.left] || consumed[p.right] {
            continue;
        }
        let right = std::mem::take(&mut lines[p.right]);
        combine(&mut lines[p.left], right, p.spaced);
        consumed[p.left] = true;
        consumed[p.right] = true;
        removed[p.right] = true;
        count += 1;
    }
    let mut drop = removed.into_iter();
    lines.retain(|_| !drop.next().unwrap());
    count
}
