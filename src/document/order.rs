//! Order page regions without touching their characters, coordinates or scores.
//! Separate panels only when a clear gutter divides vertically overlapping
//! text. Repeated short aligned cells retain their row order.

use crate::Line;
#[path = "panels.rs"]
mod panels;

fn center(line: &Line) -> u32 {
    line.rect.y + line.rect.height / 2
}

fn direction(line: &Line) -> Option<bool> {
    line.text
        .chars()
        .find(|c| c.is_alphabetic())
        .map(|c| matches!(c as u32,0x0590..=0x08ff|0xfb1d..=0xfdff|0xfe70..=0xfeff))
}

fn rtl(lines: &[Line]) -> bool {
    let mut rtl = 0;
    let mut ltr = 0;
    let mut heading = None;
    let top = lines.iter().map(|l| l.rect.y).min().unwrap_or(0);
    let bottom = lines.iter().map(|l| l.rect.bottom()).max().unwrap_or(0);
    for line in lines {
        let r = line.rect;
        let Some(right) = direction(line) else {
            continue;
        };
        if right {
            rtl += 1
        } else {
            ltr += 1
        }
        if r.y <= top + (bottom - top) / 3
            && r.width >= 4 * r.height
            && heading.is_none_or(|(h, _)| h < r.height)
        {
            heading = Some((r.height, right));
        }
    }
    // A prominent heading gives the reading direction even on a directory
    // whose individual entries use several different writing systems.
    if let Some((height, right)) = heading {
        let smaller = lines
            .iter()
            .filter(|l| l.rect.height * 3 <= height * 2)
            .count();
        if rtl.min(ltr) * 4 >= rtl + ltr || (rtl.min(ltr) > 0 && 2 * smaller >= lines.len()) {
            return right;
        }
    }
    rtl > ltr
}

// Widely separated heading fields can straddle the nominal row on
// a photographed page. Require a clear gap before the next line.
fn isolated_pair(lines: &[Line]) -> bool {
    if lines.len() < 2 {
        return false;
    }
    let a = lines[0].rect;
    let b = lines[1].rect;
    let h = a.height.max(b.height);
    let far =
        b.x.saturating_sub(a.right())
            .max(a.x.saturating_sub(b.right()));
    far >= 8 * h
        && center(&lines[1]).abs_diff(center(&lines[0])) <= h.min(far / 24 + h / 3)
        && lines
            .get(2)
            .is_none_or(|next| center(next) >= center(&lines[1]) + 2 * h)
}

fn horizontal(lines: &mut [Line], right: bool) {
    lines.sort_by_key(|l| (center(l), l.rect.x));
    let mut rest = lines;
    while let Some(first) = rest.first() {
        let y = center(first);
        let h = first.rect.height;
        let n = 1 + rest[1..]
            .iter()
            .take_while(|l| 5 * (center(l) - y) <= 3 * h.min(l.rect.height))
            .count();
        let n = if n == 1 && isolated_pair(rest) { 2 } else { n };
        let (row, tail) = rest.split_at_mut(n);
        row.sort_by_key(|l| l.rect.x);
        if right {
            row.reverse()
        }
        rest = tail;
    }
}

fn substantial(lines: &[Line], h: u32) -> bool {
    let long = lines.iter().filter(|l| l.rect.width >= 7 * h).count();
    long >= 3 && 3 * long >= lines.len()
}

fn separate(left: &[Line], right: &[Line], h: u32) -> bool {
    let range = |side: &[Line]| {
        let start = side.iter().map(|l| l.rect.y).min().unwrap();
        let end = side.iter().map(|l| l.rect.bottom()).max().unwrap();
        (start, end)
    };
    let (a, b) = range(left);
    let (c, d) = range(right);
    if b.min(d) < a.max(c) + 3 * h {
        return false;
    }
    let wide = (substantial(left, h), substantial(right, h));
    if wide.0 && wide.1 {
        return true;
    }
    if !wide.0 && !wide.1 {
        return false;
    }
    let (small, large) = if wide.0 { (right, left) } else { (left, right) };
    let mut rows: Vec<_> = large.iter().map(center).collect();
    rows.sort_unstable();
    let hits = small
        .iter()
        .filter(|l| {
            let y = center(l);
            let j = rows.partition_point(|&v| v + h / 2 < y);
            j < rows.len() && rows[j] <= y + h / 2
        })
        .count();
    hits * 4 < small.len() * 3
}

fn columns(lines: &mut [Line], h: u32) -> Option<usize> {
    // Prefer a straight gutter. The vertical warp can leave sloping column
    // walls on a camera capture, so also try shears in 1/32 pixel units.
    for slope in [0, -1, 1, -2, 2, -3, 3, -4, 4] {
        let x = |l: &Line| l.rect.x as i32 * 32 + slope * center(l) as i32;
        lines.sort_by_key(x);
        let mut end = i32::MIN / 2;
        let mut cuts = Vec::new();
        for (i, line) in lines.iter().enumerate() {
            let r = line.rect;
            if i >= 3 && i + 3 <= lines.len() && x(line) > end + (32 * h / 3) as i32 {
                cuts.push((x(line) - end, i));
            }
            end = end.max(x(line) + (r.width * 32) as i32);
        }
        cuts.sort_unstable_by(|a, b| b.cmp(a));
        for &(_, i) in cuts.iter().take(6) {
            if separate(&lines[..i], &lines[i..], h) {
                return Some(i);
            }
        }
    }
    None
}

// A table may have a wide description in one or more columns. Repeated
// simultaneous rows of short or numeric fields outweigh column width.
fn table_cells(lines: &[Line], cols: usize, h: u32) -> bool {
    let short = lines.iter().filter(|l| l.rect.width <= 9 * h).count();
    if 2 * short >= lines.len() {
        return true;
    }
    cols >= 3
        && 6 * lines
            .iter()
            .filter(|l| l.text.starts_with(char::is_numeric))
            .count()
            >= lines.len()
}

// Some cells are missing or merge into the next field. If one row size
// accounts for most labels in a compact block, keep that block together.
fn aligned_cells(lines: &[Line], h: u32) -> bool {
    if lines.len() < 8 {
        return false;
    }
    let mut counts = [0usize; 17];
    let mut remaining = lines;
    while let Some(first) = remaining.first() {
        let n = remaining
            .iter()
            .take_while(|l| l.rect.y <= first.rect.y + h / 2)
            .count();
        counts[n.min(16)] += 1;
        remaining = &remaining[n..];
    }
    counts.iter().enumerate().skip(2).any(|(cols, &rows)| {
        rows >= 4 && cols * rows * 4 >= lines.len() * 3 && table_cells(lines, cols, h)
    })
}

// Separate a continuous table from its caption and notes before choosing
// article columns. Small tables below long prose can cross several columns.
fn grid(lines: &[Line], h: u32) -> Option<(usize, usize)> {
    if lines.len() < 10 {
        return None;
    }
    let mut begin = 0;
    let mut previous = 0;
    let mut i = 0;
    while i <= lines.len() {
        let n = lines[i..].first().map_or(0, |first| {
            let y = center(first);
            lines[i..]
                .iter()
                .take_while(|l| center(l).abs_diff(y) <= 2 * h / 3)
                .count()
        });
        if n != previous {
            if previous >= 2 && i - begin >= 5 * previous {
                let body = &lines[begin..i];
                let appendix = i == lines.len()
                    && begin > 0
                    && lines[begin].rect.y >= lines[begin - 1].rect.bottom() + 2 * h
                    && 2 * lines[..begin]
                        .iter()
                        .filter(|l| l.rect.width >= 12 * h)
                        .count()
                        > begin;
                if (body.len() * 5 >= 3 * lines.len() || appendix) && table_cells(body, previous, h)
                {
                    return Some((begin, i));
                }
            }
            begin = i;
            previous = n;
        }
        if n == 0 {
            break;
        }
        i += n;
    }
    None
}

fn blocks(lines: &mut [Line], right: bool, depth: usize) {
    if lines.len() < 6 || depth >= 12 {
        horizontal(lines, right);
        return;
    }
    let mut heights: Vec<_> = lines.iter().map(|l| l.rect.height).collect();
    let h = *heights.select_nth_unstable(lines.len() / 2).1;
    lines.sort_by_key(|l| l.rect.y);
    if let Some((a, b)) = grid(lines, h) {
        blocks(&mut lines[..a], right, depth + 1);
        horizontal(&mut lines[a..b], right);
        blocks(&mut lines[b..], right, depth + 1);
        return;
    }
    let mut bottom = lines[0].rect.bottom();
    let mut gap = 0;
    let mut after = 0;
    for (i, line) in lines.iter().enumerate().skip(1) {
        let size = line.rect.y.saturating_sub(bottom);
        if size > gap {
            gap = size;
            after = i;
        }
        bottom = bottom.max(line.rect.bottom());
    }
    let headings = |rows: &[Line]| {
        rows.iter()
            .take_while(|l| l.rect.y <= rows[0].rect.y + h)
            .count()
    };
    // A new band of aligned headings restarts the column order on a
    // directory. Otherwise a sidebar may continue through a paragraph gap.
    let repeated_cards = after > 0
        && headings(&lines[after..]) >= 3
        && lines[..after]
            .windows(3)
            .any(|s| s[2].rect.y <= s[0].rect.y + h / 2);
    if gap <= 2 * h || (after >= 5 && gap < 6 * h && after + 5 <= lines.len() && !repeated_cards) {
        if gap <= 2 * h && aligned_cells(lines, h) {
            horizontal(lines, right);
            return;
        }
        if let Some(split) = columns(lines, h) {
            let (a, b) = lines.split_at_mut(split);
            blocks(a, right, depth + 1);
            blocks(b, right, depth + 1);
            if right {
                lines.rotate_left(split);
            }
            return;
        }
        if 4 * gap < 3 * h {
            horizontal(lines, right);
            return;
        }
        lines.sort_by_key(|l| l.rect.y);
    }
    let (a, b) = lines.split_at_mut(after);
    blocks(a, right, depth + 1);
    blocks(b, right, depth + 1);
}

/// Read a document in logical order. All input boxes use one page's
/// coordinate system. Call before mapping rectified regions to the source.
pub fn order(lines: &mut [Line]) {
    if !(2..=4096).contains(&lines.len())
        || lines
            .iter()
            .any(|l| l.rect.is_empty() || l.rect.bottom() > 65535 || l.rect.right() > 65535)
    {
        return;
    }
    let right = rtl(lines);
    if lines.len() >= 10 && lines.len() <= 640 {
        let mut heights: Vec<_> = lines.iter().map(|l| l.rect.height).collect();
        let h = *heights.select_nth_unstable(lines.len() / 2).1;
        lines.sort_by_key(|l| l.rect.y);
        if panels::arrange(lines, h, right) || panels::slanted_table(lines, h, right) {
            return;
        }
    }
    blocks(lines, right, 0);
}
