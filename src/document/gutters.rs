//! A single merged line can conceal the gutter of an otherwise clean
//! paragraph. Split only if both adjoining columns confirm a wide ink gap.

use crate::{Frame, Rect};

fn center(r: Rect) -> u32 {
    r.y + r.height / 2
}

fn columns(rect: Rect, left: u32, right: u32, h: u32, close: &[Rect]) -> bool {
    let cx = (left + right) / 2;
    let cy = center(rect);
    let mut ends = [0; 2];
    let mut starts = [0; 2];
    let mut overlaps = 0;
    // Require neighboring text on both sides, above and below. Otherwise
    // a large heading or point leader can look like two paragraphs.
    let mut before_after = [0u8; 2];
    for &r in close {
        let row = center(r);
        let dy = row.abs_diff(cy);
        if dy * 2 <= h || r.width < 3 * h || r.height * 2 < h || r.height > h * 2 {
            continue;
        }
        let side = usize::from(row > cy);
        let margin = h / 4 + dy / 16;
        if r.x + 2 * h < left && r.right() <= cx + margin && r.right() > rect.x + 2 * h {
            before_after[side] |= 1;
        } else if r.right() > right + 2 * h && r.x + margin >= cx && r.x + 2 * h < rect.right() {
            before_after[side] |= 2;
        }
        if r.x + 2 * h < left && r.right() >= left.saturating_sub(4 * h) && r.right() <= cx + margin
        {
            ends[side] += 1;
        } else if r.right() > right + 2 * h && r.x <= right + 4 * h && r.x + margin >= cx {
            starts[side] += 1;
        } else if r.x + margin < cx && r.right() > cx + margin {
            overlaps += 1;
        }
    }
    if before_after != [3, 3] {
        return false;
    }
    let a = ends[0] + ends[1];
    let b = starts[0] + starts[1];
    let votes = a.min(b);
    // A wider blank strip can still separate ragged text on one side,
    // provided the opposite column repeatedly stops at the same margin.
    let common = votes >= 3 && 2 * overlaps < votes;
    let ragged =
        5 * (right - left) >= 4 * h && votes >= 1 && a.max(b) >= 5 && overlaps * 2 <= a + b;
    common || ragged
}

struct Ink {
    low: u8,
    high: u8,
}

impl Ink {
    fn new(frame: Frame<'_>, r: Rect) -> Option<Self> {
        let mut hist = [0u32; 256];
        let mut n = 0;
        for y in (r.y..r.bottom()).step_by(2) {
            let from = y as usize * frame.stride + 1;
            for x in (r.x..r.right()).step_by(5) {
                let v = frame.pixels[from + x as usize * 4];
                hist[v as usize] += 1;
                n += 1;
            }
        }
        let quantile = |q: u32| {
            let mut k = 0;
            for (i, &count) in hist.iter().enumerate() {
                k += count;
                if 100 * k >= n * q {
                    return i as u8;
                }
            }
            255
        };
        let lo = quantile(4);
        let hi = quantile(96);
        let paper = quantile(50);
        let contrast = paper.abs_diff(lo).max(hi.abs_diff(paper));
        if contrast < 55 {
            return None;
        }
        let threshold = (contrast / 4).clamp(23, 55);
        Some(Self {
            low: paper.saturating_sub(threshold),
            high: paper.saturating_add(threshold),
        })
    }

    fn marked(&self, value: u8) -> bool {
        value < self.low || value > self.high
    }

    fn trim(&self, frame: Frame<'_>, r: Rect) -> Option<Rect> {
        let mut top = r.bottom();
        let mut bottom = r.y;
        for y in r.y..r.bottom() {
            let at = y as usize * frame.stride + 1;
            if (r.x..r.right()).any(|x| self.marked(frame.pixels[at + x as usize * 4])) {
                top = top.min(y);
                bottom = y + 1;
            }
        }
        (bottom > top && (bottom - top) * 2 >= r.height)
            .then(|| Rect::new(r.x, top, r.width, bottom - top))
    }
}

fn divide(
    frame: Frame<'_>,
    r: Rect,
    h: u32,
    close: &[Rect],
    mask: &mut Vec<u8>,
) -> Option<[Rect; 2]> {
    let ink = Ink::new(frame, r)?;
    mask.clear();
    mask.resize(r.width as usize, 0);
    for y in r.y..r.bottom() {
        let from = y as usize * frame.stride + r.x as usize * 4;
        let row = &frame.pixels[from..from + 4 * r.width as usize];
        for (v, p) in mask.iter_mut().zip(row.as_chunks::<4>().0) {
            *v |= ink.marked(p[1]) as u8;
        }
    }
    let mut best = None;
    let mut width = 0;
    let mut begin = r.x;
    for (i, &v) in mask.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let x = r.x + i as u32;
        let gap = x - begin;
        if gap > width
            && gap * 5 >= h * 2
            && begin >= r.x + 5 * h
            && x + 5 * h <= r.right()
            && columns(r, begin, x, h, close)
        {
            width = gap;
            best = Some((begin, x));
        }
        begin = x + 1;
    }
    let (a, b) = best?;
    let l = ink.trim(frame, Rect::new(r.x, r.y, a - r.x, r.height))?;
    let r = ink.trim(frame, Rect::new(b, r.y, r.right() - b, r.height))?;
    Some([l, r])
}

pub(super) fn split(frame: Frame<'_>, boxes: &mut Vec<Rect>) {
    if !(12..crate::engine::MAX_LINES).contains(&boxes.len())
        || frame.width < 400
        || boxes.iter().any(|r| frame.crop(*r).is_none())
        || boxes.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
    {
        return;
    }
    let n = boxes.len();
    let mut heights: Vec<_> = boxes.iter().map(|r| r.height).collect();
    let h = *heights.select_nth_unstable(n / 2).1;
    if h < 6
        || !boxes
            .iter()
            .any(|r| r.width >= 16 * h && 3 * r.width >= frame.width)
    {
        return;
    }
    let mut sorted = boxes.clone();
    sorted.sort_by_key(|r| center(*r));
    let mut mask = Vec::new();
    let mut changes = Vec::new();
    for (i, &r) in boxes.iter().enumerate() {
        if 3 * r.width < frame.width || r.width < 16 * h || r.height * 2 < h || r.height > 2 * h {
            continue;
        }
        let y = center(r);
        let left = sorted.partition_point(|p| center(*p) + 12 * h < y);
        let right = sorted.partition_point(|p| center(*p) <= y + 12 * h);
        let close = &sorted[left..right];
        if (7..=160).contains(&close.len())
            && close
                .iter()
                .filter(|p| p.width + 4 * h < r.width)
                .take(4)
                .count()
                == 4
            && let Some(parts) = divide(frame, r, h, close, &mut mask)
        {
            changes.push((i, parts));
            if changes.len() >= 32 || n + changes.len() == crate::engine::MAX_LINES {
                break;
            }
        }
    }
    for (i, [a, b]) in changes.into_iter().rev() {
        boxes[i] = a;
        boxes.insert(i + 1, b);
    }
}
