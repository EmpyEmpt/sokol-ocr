//! Use repeated text on this frame to verify visually detached prefixes.
//! Donors and proposals are collected before any lines change. No recovery
//! can seed another correction, including on the next frame.
mod graphics;
mod gutter;
mod visual;
mod words;
use crate::{Frame, Line, Rect};
use visual::Mask;

const PIXEL_BUDGET: u64 = 2 * 1024 * 1024;

fn trusted(l: &Line) -> bool {
    l.confidence >= 0.98
        && l.weakest >= 0.8
        && l.text.chars().take(4).count() >= 4
        && l.text
            .chars()
            .filter(|c| c.is_alphabetic())
            .nth(2)
            .is_some()
}

fn uncertain_symbol(line: &Line, prefix: &str, body: &str) -> bool {
    if line.weakest > 0.9 || prefix.chars().any(|c| c.is_numeric()) {
        return false;
    }
    // A well-formed short word can legitimately come before another label.
    if !prefix.chars().any(|c| c.is_alphabetic()) {
        return true;
    }
    let script = crate::language::detect(prefix).script;
    !matches!(script, "Zyyy" | "Zzzz") && crate::language::detect(body).script != script
}

fn trim_prefix(
    frame: Frame<'_>,
    line: &Line,
    donors: &[&Line],
    budget: &mut u64,
) -> Option<(usize, u32)> {
    let mut observation = None;
    for (offset, _) in line.text.char_indices().skip(1).take(3) {
        let (prefix, body) = line.text.split_at(offset);
        if body.starts_with(char::is_whitespace) || prefix.trim().is_empty() {
            continue;
        }
        let start = donors.partition_point(|l| l.text.as_str() < body);
        for donor in donors[start..]
            .iter()
            .take(4)
            .take_while(|l| l.text == body)
        {
            if observation.is_none() {
                observation = Some(Mask::from(frame, line.rect, budget)?);
            }
            let Some(template) = Mask::from(frame, donor.rect, budget) else {
                continue;
            };
            let allow = uncertain_symbol(line, prefix.trim(), body);
            let checkbox = line.weakest < 0.8
                && prefix.trim().chars().count() == 1
                && !prefix.trim().chars().any(char::is_numeric);
            if let Some(px) = observation.as_ref()?.suffix(allow, checkbox, &template) {
                return Some((offset, px));
            }
        }
    }
    None
}

fn remove(line: &mut Line, offset: usize, px: u32) {
    line.text.drain(..offset);
    line.rect = Rect::new(
        line.rect.x + px,
        line.rect.y,
        line.rect.width - px,
        line.rect.height,
    );
    // Word ranges may contain the icon and the first label token together.
    // Keep only ranges intersecting the retained source text.
    let mut left = line.text.split_whitespace();
    let count = left.clone().count();
    let drop = line.words.len().saturating_sub(count);
    line.words.drain(..drop);
    for word in &mut line.words {
        if let Some(text) = left.next() {
            word.text.clear();
            word.text.push_str(text);
        }
        word.rect = word.rect.intersection(line.rect).unwrap_or(line.rect);
    }
}

// A repeated control can be a donor in its own right. Look for an
// equally sized square at the same margin, followed by a detached
// alphabetic label. One incidence alone needs matching text elsewhere.
struct Control {
    row: usize,
    mask: Mask,
    shape: Rect,
    offset: usize,
    px: u32,
    grid: bool,
}

fn controls(
    frame: Frame<'_>,
    lines: &[Line],
    budget: &mut u64,
    changes: &mut Vec<(usize, (usize, u32))>,
) {
    let mut margins = lines
        .iter()
        .enumerate()
        .filter_map(|(row, line)| {
            let (head, body) = line.text.split_once(' ')?;
            (head.len() <= 8
                && (1..=2).contains(&head.chars().count())
                && body.starts_with(char::is_alphabetic)
                && body.chars().filter(|c| c.is_alphabetic()).nth(2).is_some())
            .then_some((line.rect.x, row, head))
        })
        .collect::<Vec<_>>();
    margins.sort_unstable_by_key(|m| m.0);
    let mut candidates = Vec::new();
    for (j, &(x, row, head)) in margins.iter().enumerate() {
        if (j == 0 || margins[j - 1].0 + 1 < x) && margins.get(j + 1).is_none_or(|m| m.0 > x + 1) {
            continue;
        }
        let line = &lines[row];
        let Some(mask) = Mask::from(frame, line.rect, budget) else {
            continue;
        };
        let Some((shape, text)) = mask.detached() else {
            continue;
        };
        let grid = mask.graphic(shape);
        if shape.width.abs_diff(shape.height) * 4 > shape.height
            || !(grid || (!head.chars().any(char::is_numeric) && mask.outline(shape)))
        {
            continue;
        }
        candidates.push(Control {
            row,
            mask,
            shape,
            offset: head.len() + 1,
            px: text.x,
            grid,
        });
        if candidates.len() == 128 {
            break;
        }
    }
    for a in &candidates {
        if changes.iter().any(|(i, _)| *i == a.row) {
            continue;
        }
        let p = &lines[a.row];
        if candidates.iter().any(|b| {
            let q = &lines[b.row];
            a.row != b.row
                && a.grid == b.grid
                && (a.grid || p.weakest.min(q.weakest) < 0.90)
                && p.rect.x.abs_diff(q.rect.x) <= 1
                && p.rect.y.abs_diff(q.rect.y) >= p.rect.height
                && a.px.abs_diff(b.px) <= 1
                && a.shape.width.abs_diff(b.shape.width) <= 1
                && a.shape.height.abs_diff(b.shape.height) <= 1
                && a.mask.correlation(a.shape, &b.mask, b.shape) >= 0.95
        }) {
            changes.push((a.row, (a.offset, a.px)));
        }
    }
    changes.sort_unstable_by_key(|v| v.0);
}

// A decimal readout can lose the typographic minus on a tightly spaced
// numeric strip. A second signed value in the same column can identify
// its shape. Never rewrite integer counters: a monospaced ASCII hyphen
// can fill exactly the same width as a minus, even at high confidence.
fn signed_values(frame: Frame<'_>, lines: &mut [Line], budget: &mut u64) {
    if !lines
        .iter()
        .any(|l| l.text.starts_with('-') && l.text.contains(['.', ',']))
        || !lines.iter().any(|l| l.text.starts_with('−'))
    {
        return;
    }
    let mut donors = Vec::new();
    let mut targets = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(value) = line.text.strip_prefix(['-', '−']) else {
            continue;
        };
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
        let donor = line.text.starts_with('−');
        let numeric = match value.split_once(['.', ',']) {
            Some((a, b)) => digits(a) && digits(b),
            None => donor && digits(value),
        };
        if !numeric
            || line.confidence < 0.75
            || !matches!(line.words.as_slice(), [word] if word.text == line.text)
        {
            continue;
        }
        let Some(stroke) = Mask::from(frame, line.rect, budget).and_then(|m| m.minus()) else {
            continue;
        };
        if donor {
            donors.push((line.rect, stroke));
        } else {
            targets.push((i, stroke));
        }
    }
    for (i, stroke) in targets {
        let line = &mut lines[i];
        let r = line.rect;
        if donors.iter().take(128).any(|&(a, other)| {
            a.height.abs_diff(r.height) <= 1
                && (a.x.abs_diff(r.x) <= 1 || a.right().abs_diff(r.right()) <= 1)
                && stroke.width.abs_diff(other.width) <= 1
                && stroke.height.abs_diff(other.height) <= 1
                && stroke.y.abs_diff(other.y) <= 1
        }) {
            line.text.replace_range(..1, "−");
            line.words[0].text.clone_from(&line.text);
        }
    }
}

pub(crate) fn refine(frame: Frame<'_>, lines: &mut Vec<Line>) {
    lines.retain(|line| !graphics::graphic(frame, line));
    if lines.len() < 2 {
        return;
    }
    let mut donors: Vec<_> = lines.iter().filter(|l| trusted(l)).collect();
    donors.sort_unstable_by(|a, b| {
        a.text
            .cmp(&b.text)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });
    let mut changes = Vec::new();
    let mut budget = PIXEL_BUDGET;
    for (i, line) in lines.iter().enumerate() {
        if let Some(cut) = trim_prefix(frame, line, &donors, &mut budget) {
            changes.push((i, cut));
        }
    }
    controls(frame, lines, &mut budget, &mut changes);
    let corrections = words::find(frame, lines, &mut budget);
    for edit in corrections {
        if changes
            .binary_search_by_key(&edit.row, |(row, _)| *row)
            .is_err()
        {
            edit.apply(lines);
        }
    }
    for (i, (offset, px)) in changes {
        remove(&mut lines[i], offset, px);
    }
    signed_values(frame, lines, &mut budget);
    gutter::split(frame, lines);
}
