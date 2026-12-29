//! ScreenCaptureKit may round an entire opaque surface differently on a
//! later capture. Only the opt-in live OCR path discounts this variation.

use super::damage::{BLOCK, Plan};
use crate::{Frame, Rect};

type Pixel = [u8; 4];

fn rounding(a: Pixel, b: Pixel) -> bool {
    a[3] == 255
        && b[3] == 255
        && a[0].abs_diff(b[0]) <= 1
        && a[1].abs_diff(b[1]) <= 1
        && a[2].abs_diff(b[2]) <= 1
}

/// Require a common RGB shift at a quarter of the sample sites spread
/// over all four quadrants. Sampling can only enable closer inspection:
/// every pixel is still compared, including pixels between sample sites.
pub(super) fn widespread(frame: Frame<'_>, previous: &super::Rows) -> bool {
    if frame.width < 32 || frame.height < 32 {
        return false;
    }
    let mut votes = [(0u16, 0u8); 27];
    for j in 0..16 {
        let y = (j * 2 + 1) * frame.height as usize / 32;
        let row = Row::at(frame, previous, y);
        for i in 0..16 {
            let x = (i * 2 + 1) * frame.width as usize / 32;
            let (a, b) = (row.old[x], row.new[x]);
            if a != b && rounding(a, b) {
                let delta = |k: usize| b[k] as usize + 1 - a[k] as usize;
                let id = 9 * delta(0) + 3 * delta(1) + delta(2);
                votes[id].0 += 1;
                votes[id].1 |= 1 << (j / 8 * 2 + i / 8);
            }
        }
    }
    votes
        .iter()
        .any(|&(n, quadrants)| n >= 64 && quadrants == 15)
}

#[derive(Clone, Copy)]
struct Row<'a> {
    old: &'a [Pixel],
    new: &'a [Pixel],
}

impl<'a> Row<'a> {
    fn at(frame: Frame<'a>, previous: &'a super::Rows, y: usize) -> Self {
        let n = frame.width as usize * 4;
        let start = y * frame.stride;
        Self {
            old: previous[y].bytes.as_chunks::<4>().0,
            new: frame.pixels[start..start + n].as_chunks::<4>().0,
        }
    }

    /// The common case is a solid fill. Check the surrounding pixels too:
    /// even a one-level difference may introduce an edge at a block border.
    fn flat(self, above: Row, below: Row, start: usize, end: usize) -> bool {
        let left = start.saturating_sub(1);
        let right = (end + 1).min(self.old.len());
        let block = start..end;
        self.old[left..right - 1] == self.old[left + 1..right]
            && self.new[left..right - 1] == self.new[left + 1..right]
            && self.old[block.clone()] == above.old[block.clone()]
            && self.new[block.clone()] == above.new[block.clone()]
            && self.old[block.clone()] == below.old[block.clone()]
            && self.new[block.clone()] == below.new[block]
    }
}

/// A partial read creates a composite reference. Don't confuse a color
/// discontinuity at its boundary with a real one-level stroke being erased.
fn read_together(history: &[Rect], a: (usize, usize), b: (usize, usize)) -> bool {
    for &region in history.iter().rev() {
        let contains = |(x, y): (usize, usize)| {
            (region.x..region.right()).contains(&(x as u32))
                && (region.y..region.bottom()).contains(&(y as u32))
        };
        let (left, right) = (contains(a), contains(b));
        if left || right {
            return left && right;
        }
    }
    true
}

fn edge_changed(row: Row, above: Row, below: Row, x: usize, y: usize, history: &[Rect]) -> bool {
    let edge = |other: Row, i, j| {
        let was_flat = row.old[x] == other.old[i];
        let now_flat = row.new[x] == other.new[i];
        was_flat != now_flat && (was_flat || read_together(history, (x, y), (i, j)))
    };
    (x != 0 && edge(row, x - 1, y))
        || (x + 1 < row.old.len() && edge(row, x + 1, y))
        || edge(above, x, y.saturating_sub(1))
        || edge(below, x, y + 1)
}

pub(super) fn damage(frame: Frame<'_>, previous: &super::Rows, history: &[Rect]) -> Option<Plan> {
    if !widespread(frame, previous) {
        return None;
    }
    let bounds = frame.bounds();
    let mut plan = Plan::default();
    let mut broad = false;
    let width = frame.width as usize;
    let height = frame.height as usize;
    for y in 0..height {
        let row = Row::at(frame, previous, y);
        if row.old == row.new {
            continue;
        }
        if broad {
            plan.changed_pixels +=
                row.old.iter().zip(row.new).filter(|(a, b)| a != b).count() as u64;
            continue;
        }
        let above = Row::at(frame, previous, y.saturating_sub(1));
        let below = Row::at(frame, previous, (y + 1).min(height - 1));
        for start in (0..width).step_by(BLOCK) {
            let end = (start + BLOCK).min(width);
            if row.old[start..end] == row.new[start..end] {
                continue;
            }
            if rounding(row.old[start], row.new[start]) && row.flat(above, below, start, end) {
                plan.changed_pixels += (end - start) as u64;
                plan.ignored_pixels += (end - start) as u64;
                continue;
            }
            let mut first = end;
            let mut last = start;
            for x in start..end {
                let (a, b) = (row.old[x], row.new[x]);
                if a == b {
                    continue;
                }
                plan.changed_pixels += 1;
                if rounding(a, b) && !edge_changed(row, above, below, x, y, history) {
                    plan.ignored_pixels += 1;
                } else {
                    first = first.min(x);
                    last = x + 1;
                }
            }
            if !broad && first < last {
                broad = plan.record(first, y, last - first, bounds);
            }
        }
    }
    Some(if broad {
        Plan::full(bounds, plan.changed_pixels)
    } else {
        plan
    })
}
