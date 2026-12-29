//! A connected headline can span a whole word, or touch ink on another
//! baseline. Use blank strips of paper to repair the resulting fragmented
//! or vertically connected lines on dense, plain-background pages.

use super::{Rect, Surface, distance};

#[derive(Clone, Copy, Default)]
struct Ink {
    first: u32,
    end: u32,
    pixels: u32,
}

impl Ink {
    fn add(&mut self, y: u32) {
        if self.pixels == 0 {
            self.first = y;
        }
        self.end = y + 1;
        self.pixels += 1;
    }
}

fn spans(columns: &[Ink], h: u32, rows: &mut Vec<Rect>) {
    let mut left = 0;
    let mut right = 0;
    let mut top = u32::MAX;
    let mut bottom = 0;
    let mut ink = 0;
    let mut flush = |left, right, top, bottom, ink: u32| {
        if right >= left + 4 * h {
            let r = Rect::new(left, top, right - left, bottom - top);
            let area = r.area();
            if r.height * 2 >= h
                && r.height * 2 <= 3 * h
                && u64::from(ink) * 25 >= area
                && u64::from(ink) * 2 <= area
            {
                rows.push(r);
            }
        }
    };
    for (x, column) in columns.iter().enumerate() {
        if column.pixels == 0 {
            continue;
        }
        let x = x as u32;
        if x > right + h || ink == 0 {
            flush(left, right, top, bottom, ink);
            left = x;
            top = u32::MAX;
            bottom = 0;
            ink = 0;
        }
        top = top.min(column.first);
        bottom = bottom.max(column.end);
        right = x + 1;
        ink += column.pixels;
    }
    flush(left, right, top, bottom, ink);
}

fn project(frame: impl Surface, background: [u8; 4], h: u32) -> Vec<Rect> {
    let width = frame.width() as usize;
    let mut columns = vec![Ink::default(); width];
    let mut mask = vec![0u8; width.next_multiple_of(8)];
    let mut bands = Vec::new();
    let mut scratch = [Vec::new(), Vec::new()];
    let mut active = false;
    for y in 1..frame.height() {
        let (above, row) = frame.pair(y, &mut scratch);
        for (y, bytes) in [(y - 1, above), (y, row)]
            .into_iter()
            .skip(usize::from(y > 1))
        {
            // Compute a vectorizable byte mask, then update only columns
            // containing ink. The last word has fixed zero padding.
            for (&pixel, flag) in bytes.as_chunks::<4>().0.iter().zip(&mut mask) {
                *flag = u8::from((pixel[3] >= 128) & (distance(pixel, background) >= 48));
            }
            let mut occupied = false;
            for (i, &word) in mask.as_chunks::<8>().0.iter().enumerate() {
                let mut bits = u64::from_le_bytes(word);
                while bits != 0 {
                    let x = i * 8 + bits.trailing_zeros() as usize / 8;
                    columns[x].add(y);
                    occupied = true;
                    bits &= bits - 1;
                }
            }
            if active && !occupied {
                spans(&columns, h, &mut bands);
                if bands.len() > 512 {
                    return Vec::new();
                }
                columns.fill(Ink::default());
            }
            active = occupied;
        }
    }
    if active {
        spans(&columns, h, &mut bands);
    }
    bands
}

pub(super) fn repair(frame: impl Surface, lines: &mut Vec<Rect>) {
    let area = u64::from(frame.width()) * u64::from(frame.height());
    if !(4..=512).contains(&lines.len()) || area > 16 * 1024 * 1024 {
        return;
    }
    let long = |r: &&Rect| (9..=100).contains(&r.height) && r.width >= 12 * r.height;
    if lines.iter().filter(long).map(|r| r.area()).sum::<u64>() * 6 < area {
        return;
    }
    let mut heights: Vec<_> = lines.iter().filter(long).map(|r| r.height).collect();
    let n = heights.len();
    if n < 4 {
        return;
    }
    let h = *heights.select_nth_unstable(n / 2).1;
    let right = frame.width() - 1;
    let bottom = frame.height() - 1;
    let bg = frame.pixel(0, 0);
    if bg[3] < 250
        || [(right, 0), (0, bottom), (right, bottom)]
            .iter()
            .any(|&(x, y)| {
                let p = frame.pixel(x, y);
                p[3] < 250 || distance(p, bg) > 12
            })
    {
        return;
    }
    let projected = project(frame, bg, h);
    if !(4..=512).contains(&projected.len()) {
        return;
    }
    // Require agreement with ordinary detection before using the profile.
    // Replace a fragment only where there is existing text evidence, and
    // account for all rows of any component shared across baselines.
    let mut anchors = 0;
    let mut coverage = vec![0u64; lines.len()];
    let mut additions = Vec::new();
    let mut parts = Vec::new();
    for p in projected {
        parts.clear();
        let mut partial = false;
        let mut stable = false;
        for (i, &r) in lines.iter().enumerate() {
            let Some(overlap) = p.intersection(r) else {
                continue;
            };
            let size = overlap.area();
            if size * 2 < p.area().min(r.area()) {
                continue;
            }
            stable |= size * 5 >= p.area().max(r.area()) * 4;
            partial |= r.x + h / 3 < p.x || p.right() + h / 3 < r.right();
            parts.push((i, size));
        }
        if stable && p.width >= 10 * h {
            anchors += 1;
        }
        if parts.is_empty() || partial {
            continue;
        }
        if parts.len() == 1 {
            let old = lines[parts[0].0];
            if old.height * 2 < 3 * h && p.width < old.width + h {
                continue;
            }
        }
        // Preserve the original height of ordinary fragments. A detached
        // vowel mark can lie across a completely blank row of pixels.
        let mut row = p;
        for &(i, size) in &parts {
            coverage[i] += size;
            let old = lines[i];
            if old.height * 2 < 3 * h {
                let top = row.y.min(old.y);
                row.height = row.bottom().max(old.bottom()) - top;
                row.y = top;
            }
        }
        additions.push(row);
    }
    if anchors < 4
        || additions.is_empty()
        || coverage
            .iter()
            .zip(lines.iter())
            .any(|(&n, r)| n > 0 && n * 2 < r.area())
    {
        return;
    }
    let mut used = coverage.into_iter();
    lines.retain(|_| used.next() == Some(0));
    lines.extend(additions);
    crate::incremental::sort_reading_order(lines, |r| *r);
    lines.dedup();
}
