//! Separate panes only when a clear gutter divides independent runs of text.
//! Start with visual rows and keep them intact on ambiguous layouts.

use crate::{Line, Rect};

fn center(r: Rect) -> u32 {
    r.y + r.height / 2
}

// An isolated title or status bar can span the whole window.
fn margin<'a>(mut lines: impl Iterator<Item = &'a Line>, h: u32) -> usize {
    let y = center(lines.next().unwrap().rect);
    for (i, line) in lines.enumerate() {
        let d = center(line.rect).abs_diff(y);
        if d > h {
            return if d > 3 * h { i + 1 } else { 0 };
        }
    }
    0
}

// Count aligned and independent rows only where the two panes overlap.
// Count each row once, even if a table has many cells or some are missing.
fn independent(rects: &[Rect], x: u32, h: u32) -> bool {
    let mut top = [u32::MAX; 2];
    let mut bottom = [0; 2];
    for &r in rects {
        let side = usize::from(r.x >= x);
        top[side] = top[side].min(r.y);
        bottom[side] = bottom[side].max(r.bottom());
    }
    let top = top[0].max(top[1]);
    let bottom = bottom[0].min(bottom[1]);
    let tolerance = h / 3;
    // Each bit records one occupied side of the gutter in this row.
    let mut rows = [0; 4];
    let mut anchor = 0;
    let mut mask = 0;
    for &r in rects {
        let y = center(r);
        if r.bottom() <= top || r.y >= bottom {
            continue;
        }
        if mask == 0 || y > anchor + tolerance {
            rows[mask] += 1;
            anchor = y;
            mask = 0;
        }
        mask |= if r.x < x { 1 } else { 2 };
    }
    rows[mask] += 1;
    let separate = rows[1].min(rows[2]);
    separate >= 3 && separate > rows[3]
}

// Readers already return each fragment in logical order. Separately
// detected fragments still arrive in increasing screen x.
fn rtl(line: &Line) -> bool {
    line.text
        .chars()
        .find(|c| c.is_alphabetic())
        .is_some_and(|c| matches!(c as u32, 0x0590..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff))
}

pub(crate) fn sort(lines: &mut [Line]) {
    panes(lines);
    // A row of localized UI buttons can also read entirely in RTL.
    // Change the fragment order only on pages with sustained prose.
    if lines
        .iter()
        .filter(|l| l.rect.width >= 12 * l.rect.height && rtl(l))
        .take(4)
        .count()
        < 4
    {
        return;
    }
    // Keep distinct controls and mixed-language runs in their existing
    // order. In prose, reverse nearby RTL fragments on a common baseline.
    for run in lines.chunk_by_mut(|a, b| {
        let (x, y) = (a.rect, b.rect);
        let h = x.height.max(y.height);
        x.x < y.x
            && x.right() <= y.x + h / 4
            && y.x <= x.right() + 3 * h
            && center(x).abs_diff(center(y)) * 2 <= x.height.min(y.height)
            && rtl(a)
            && rtl(b)
    }) {
        if run.len() > 1 && run.iter().any(|r| r.rect.width >= 5 * r.rect.height) {
            run.reverse();
        }
    }
}

// Separate newspaper columns can share a baseline grid. Require several
// nearly full measures, continuous vertical fill and a substantial width.
// Short labels or sparse cells still use the independent-row rule.
fn prose(side: &[Rect], h: u32) -> bool {
    let width = side.iter().map(|r| r.right()).max().unwrap() - side[0].x;
    if width < 14 * h {
        return false;
    }
    let top = side.iter().map(|r| r.y).min().unwrap();
    let end = side.iter().map(|r| r.bottom()).max().unwrap();
    let long = side.iter().filter(|r| 3 * r.width >= 2 * width).count();
    let ink = side
        .iter()
        .map(|r| u64::from(r.width) * u64::from(h.min(r.height)))
        .sum::<u64>();
    long >= 4 && end - top >= 5 * h && ink * 5 >= u64::from(end - top) * u64::from(width) * 2
}

fn panes(lines: &mut [Line]) {
    const MIN: usize = 4;
    if lines.len() < 2 * MIN {
        return;
    }
    let mut rects: Vec<_> = lines.iter().map(|line| line.rect).collect();
    let h = rects
        .select_nth_unstable_by_key(lines.len() / 2, |r| r.height)
        .1
        .height;
    let start = margin(lines.iter(), h);
    let end = lines.len() - margin(lines.iter().rev(), h);
    if end < start + 2 * MIN {
        return;
    }
    let body = &mut lines[start..end];
    rects.clear();
    rects.extend(body.iter().map(|l| l.rect));
    rects.sort_unstable_by_key(|r| (r.x, r.width));

    // Require a repeated left edge of substantial text on each side.
    let anchored = |side: &[Rect]| {
        side.windows(MIN)
            .any(|w| w[MIN - 1].x - w[0].x <= h && w.iter().all(|r| r.width >= 2 * h))
    };
    let mut starts = Vec::new();
    let mut right = 0;
    for (i, r) in rects.iter().enumerate() {
        if i == 0 || r.x >= right + 2 * h {
            starts.push(i);
            // Many columns suggest a spreadsheet. Bound the number of merges.
            if starts.len() > 8 {
                return;
            }
        }
        right = right.max(r.right());
    }
    starts.push(rects.len());

    // Merge related neighbors before committing any cuts. For example, two
    // sparse payment columns may never coincide with one another, but both
    // line up with the dates in the first column of the same ledger.
    let mut pair = Vec::new();
    while starts.len() > 2 {
        let mut kept = vec![0];
        for &[a, b, c] in starts.array_windows() {
            if prose(&rects[a..b], h) && prose(&rects[b..c], h) {
                kept.push(b);
            } else if anchored(&rects[a..b]) && anchored(&rects[b..c]) {
                pair.clear();
                pair.extend_from_slice(&rects[a..c]);
                pair.sort_unstable_by_key(|r| center(*r));
                if independent(&pair, rects[b].x, h) {
                    kept.push(b);
                }
            }
        }
        kept.push(rects.len());
        if kept.len() == starts.len() {
            // Recompute row anchors within each pane. A nearby sidebar
            // label can otherwise divide a single table row in two.
            body.sort_unstable_by_key(|line| line.rect.x);
            let descending = kept.array_windows().all(|&[a, b]| {
                prose(&rects[a..b], h)
                    && body[a..b].iter().filter(|line| rtl(line)).count() * 2 > b - a
            });
            for &[a, b] in kept.array_windows() {
                let pane = &mut body[a..b];
                crate::incremental::sort_reading_order(pane, |line| line.rect);
                if descending {
                    pane.reverse();
                }
            }
            if descending {
                body.reverse();
            }
            break;
        }
        starts = kept;
    }
}
