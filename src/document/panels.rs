//! A regular directory is read by rows of panels. Within one panel, its
//! heading and body remain together, even across a neighboring panel's text.
use super::{blocks, center, direction, horizontal};
use crate::Line;

struct PanelRow {
    start: usize,
    end: usize,
    centers: Vec<u32>,
}

fn lanes(lines: &[Line], h: u32) -> Vec<Vec<usize>> {
    let mut keys: Vec<_> = (0..lines.len()).collect();
    keys.sort_by_key(|&i| lines[i].rect.x);
    let mut right = 0;
    let mut out: Vec<Vec<usize>> = Vec::new();
    for i in keys {
        let r = lines[i].rect;
        if out.is_empty() || r.x > right + h / 3 {
            out.push(Vec::new());
        }
        out.last_mut().unwrap().push(i);
        right = right.max(r.right());
    }
    out
}

fn segment(lines: &[Line], a: usize, b: usize, h: u32) -> Option<PanelRow> {
    let part = &lines[a..b];
    if !(4..=80).contains(&part.len()) {
        return None;
    }
    let groups = lanes(part, h);
    if !(2..=12).contains(&groups.len()) {
        return None;
    }
    let mut centers = Vec::new();
    let mut distinct = 0;
    let mut ymin = u32::MAX;
    let mut ymax = 0;
    for group in groups {
        if group.len() == 1 {
            continue;
        }
        if group.len() > 10 {
            return None;
        }
        let first = part[*group.iter().min()?].rect;
        let width = group.iter().map(|&i| part[i].rect.width).max()?;
        if width < 4 * h {
            return None;
        }
        if first.width * 5 <= width * 4 || first.height * 4 >= h * 5 {
            distinct += 1;
        }
        ymin = ymin.min(first.y);
        ymax = ymax.max(first.y);
        let x = group.iter().map(|&i| part[i].rect.x).min()?;
        let end = group.iter().map(|&i| part[i].rect.right()).max()?;
        centers.push((x + end) / 2);
    }
    if centers.len() < 2
        || 2 * distinct < centers.len()
        || ymax - ymin > h + (centers.last()? - centers[0]) / 16
    {
        return None;
    }
    Some(PanelRow {
        start: a,
        end: b,
        centers,
    })
}

fn related(a: &PanelRow, b: &PanelRow, h: u32) -> bool {
    // A continuous column between two card-like rows is evidence
    // of flowing prose. Its headings do not define a row-major grid.
    (a.end == b.start || b.end == a.start)
        && a.centers.len() == b.centers.len()
        && a.centers
            .iter()
            .zip(&b.centers)
            .all(|(&x, &y)| x.abs_diff(y) <= 8 * h)
}

fn row(lines: &mut [Line], h: u32, right: bool) {
    let mut widths: Vec<_> = lanes(lines, h).iter().map(Vec::len).collect();
    lines.sort_by_key(|l| l.rect.x);
    if right {
        lines.reverse();
        widths.reverse();
    }
    let mut start = 0;
    for n in widths {
        horizontal(&mut lines[start..start + n], right);
        start += n;
    }
}

fn remainder(lines: &mut [Line], h: u32, right: bool) {
    if (2..=8).contains(&lines.len()) {
        let a = lines[0].rect;
        let b = lines[1].rect;
        if a.y.abs_diff(b.y) <= 2 * h && (a.right() + 3 * h <= b.x || b.right() + 3 * h <= a.x) {
            if (a.x > b.x) != right {
                lines.swap(0, 1);
            }
            blocks(&mut lines[2..], right, 1);
            return;
        }
    }
    blocks(lines, right, 1);
}

pub(super) fn arrange(lines: &mut [Line], h: u32, right: bool) -> bool {
    let mut cuts = vec![0];
    let mut bottom = lines[0].rect.bottom();
    for (i, l) in lines.iter().enumerate().skip(1) {
        if l.rect.y > bottom + 2 * h {
            cuts.push(i);
        }
        bottom = bottom.max(l.rect.bottom());
    }
    cuts.push(lines.len());
    let mut rows = Vec::new();
    let mut k = 0;
    while k + 1 < cuts.len() {
        let mut a = cuts[k];
        let mut b = cuts[k + 1];
        k += 1;
        // A single large title at the top may be close to the first row.
        if a == 0
            && b >= 5
            && lines[0].rect.height * 5 >= h * 6
            && lines[1].rect.y > lines[0].rect.bottom() + h
        {
            a += 1;
        }
        let mut candidate = segment(lines, a, b, h);
        if candidate.is_none()
            && (2..=12).contains(&(b - a))
            && lines[b - 1].rect.y <= lines[a].rect.y + 2 * h
            && let Some(&c) = cuts.get(k + 1)
            && lines[b].rect.y <= lines[b - 1].rect.bottom() + 3 * h
            && let Some(body) = segment(lines, a, c, h)
            && body.centers.len() == b - a
        {
            // Headings have their own spacing above the body.
            candidate = Some(body);
            b = c;
            k += 1;
        }
        if let Some(mut item) = candidate {
            // A short strip of aligned labels beneath the bodies may
            // contain each panel's count or caption.
            if let Some(&c) = cuts.get(k + 1)
                && c - b >= item.centers.len()
                && c - b <= item.centers.len() * 3
                // A short label may arrive as several separate words.
                // Count nearby fragments as one for this decision only.
                && (c - b <= item.centers.len() * 2
                    || lanes(&lines[b..c], 6 * h).len() <= item.centers.len() * 2)
                && lines[c - 1].rect.y <= lines[b].rect.y + 2 * h
                && lines[b..c].iter().all(|l| l.rect.width < 12 * h)
                && let Some(longer) = segment(lines, a, c, h)
                && longer.centers.len() == item.centers.len()
            {
                item = longer;
                k += 1;
            }
            rows.push(item);
        }
    }
    // A bilingual or international directory may contain very few
    // entries in the masthead's own script. Trust a matching pair of
    // prominent masthead fields for the overall reading direction.
    let right = if rows.first().is_some_and(|r| r.start == 2)
        && lines[0].rect.y.abs_diff(lines[1].rect.y) <= 2 * h
        && lines[..2]
            .iter()
            .all(|l| l.rect.height * 10 >= 11 * h && l.rect.width >= 4 * h)
        && let Some(dir) = direction(&lines[0])
        && direction(&lines[1]) == Some(dir)
    {
        dir
    } else {
        right
    };
    let mut end = 0;
    for (i, item) in rows.iter().enumerate() {
        let prior = i > 0 && related(item, &rows[i - 1], h);
        let next = rows.get(i + 1).is_some_and(|other| related(item, other, h));
        if !prior && !next {
            continue;
        }
        remainder(&mut lines[end..item.start], h, right);
        row(&mut lines[item.start..item.end], h, right);
        end = item.end;
    }
    if end == 0 {
        return false;
    }
    remainder(&mut lines[end..], h, right);
    true
}

// Columns of a photographed timetable can be tilted enough to put the last
// field of one row above its first field. Score small shears by the number of
// aligned fields in a dominant repeated row, with the original scale first.
fn ordinate(l: &Line, shear: i32) -> i32 {
    64 * center(l) as i32 - shear * (l.rect.x + l.rect.width / 2) as i32
}
pub(super) fn slanted_table(lines: &mut [Line], h: u32, right: bool) -> bool {
    if lines.len() < 15 || 2 * lines.iter().filter(|l| l.rect.width < 10 * h).count() < lines.len()
    {
        return false;
    }
    let mut keys = Vec::with_capacity(lines.len());
    let mut best = None;
    let mut score = 0;
    for slope in [0, -1, 1, -2, 2, -3, 3, -4, 4] {
        keys.clear();
        keys.extend(lines.iter().map(|l| ordinate(l, slope)));
        keys.sort_unstable();
        let mut counts = [0usize; 13];
        let mut first = [0usize; 13];
        let mut last = [0usize; 13];
        let mut error = [0usize; 13];
        let mut begin_row = [0usize; 13];
        let mut end_row = [0usize; 13];
        let mut row_number = 0usize;
        let mut i = 0;
        while i < keys.len() {
            let end = i + keys[i..]
                .iter()
                .take_while(|&&y| y <= keys[i] + 48 * h as i32)
                .count();
            let n = end - i;
            row_number += 1;
            if (3..=12).contains(&n) {
                if counts[n] == 0 {
                    first[n] = i;
                    begin_row[n] = row_number;
                }
                counts[n] += 1;
                last[n] = end;
                end_row[n] = row_number;
                error[n] += (keys[end - 1] - keys[i]) as usize;
            }
            i = end;
        }
        for n in 3..=12 {
            let rows = counts[n];
            let cells = rows * n;
            // Splitting one field into two words adds a field, but still
            // affects only one row of the candidate table.
            if rows < 5
                || 7 * cells < 4 * lines.len()
                || 4 * rows < 3 * (end_row[n] - begin_row[n] + 1)
            {
                continue;
            }
            let pitch = (keys[last[n] - 1] - keys[first[n]]) as usize;
            // Account for partial rows when estimating vertical pitch.
            // Counting only complete rows exaggerates the spacing on
            // dense newspaper columns with interspersed short phrases.
            if pitch * n < 96 * h as usize * (last[n] - first[n] - n) {
                continue;
            }
            let value = 128 * h as usize * cells - error[n];
            if value > score {
                score = value;
                best = Some((first[n], last[n], slope));
            }
        }
    }
    let Some((a, b, slope)) = best else {
        return false;
    };
    // A tall vertical label crossing several rows has no single row
    // assignment. Leave this layout to the ordinary recursive cuts.
    if lines.iter().any(|l| {
        l.rect.height >= 2 * h
            && 2 * l.rect.width < l.rect.height
            && l.rect.y > lines[0].rect.y + 4 * h
    }) {
        return false;
    }
    lines.sort_by_key(|l| ordinate(l, slope));
    blocks(&mut lines[..a], right, 1);
    align_edges(&mut lines[..a], h, right, slope);
    let mut i = a;
    while i < b {
        let start = ordinate(&lines[i], slope);
        // The fit uses a strict threshold for complete rows. Permit
        // a split field to extend the last row while still enforcing
        // less than a line height of displacement.
        let end = i + lines[i..]
            .iter()
            .take_while(|l| ordinate(l, slope) <= start + 64 * h as i32)
            .count();
        let row = &mut lines[i..end];
        row.sort_by_key(|l| l.rect.x);
        if right {
            row.reverse();
        }
        i = end;
    }
    blocks(&mut lines[i..], right, 1);
    align_edges(&mut lines[i..], h, right, slope);
    true
}

fn align_edges(lines: &mut [Line], h: u32, right: bool, slope: i32) {
    if lines.len() > 10 {
        return;
    }
    let mut i = 0;
    while i + 1 < lines.len() {
        let a = lines[i].rect;
        let b = lines[i + 1].rect;
        if (a.right() + 3 * h <= b.x || b.right() + 3 * h <= a.x)
            && ordinate(&lines[i], slope).abs_diff(ordinate(&lines[i + 1], slope)) <= 64 * h
        {
            if (a.x > b.x) != right {
                lines.swap(i, i + 1);
            }
            i += 1;
        }
        i += 1;
    }
}
