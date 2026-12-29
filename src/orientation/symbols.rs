//! Repeated non-text marks can produce confident strings in many scripts.
//! Use the original contours, including those too small to read as words.
//! Isolated icons and occasional repeated letters provide little evidence.
use super::{edges::Contour, geometry::union};
use crate::{Frame, Line, Rect, layout::Surface};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Bar,
    Square,
    Ring,
    Disk,
}

fn shape(frame: Frame<'_>, r: Rect) -> Option<Shape> {
    let (w, h) = (r.width, r.height);
    if !(4..=64).contains(&w)
        || !(6..=64).contains(&h)
        || w * 6 < h
        || w > h * 2
        || r.x == 0
        || r.y == 0
    {
        return None;
    }
    let bg = frame.pixel(r.x - 1, r.y - 1);
    let mut peak = 0;
    let mut levels = [0u8; 64 * 64];
    let mask = &mut levels[..(w * h) as usize];
    for (y, row) in mask.chunks_exact_mut(w as usize).enumerate() {
        for (x, p) in row.iter_mut().enumerate() {
            let v = frame.pixel(r.x + x as u32, r.y + y as u32);
            *p = bg[0]
                .abs_diff(v[0])
                .max(bg[1].abs_diff(v[1]))
                .max(bg[2].abs_diff(v[2]));
            peak = peak.max(*p);
        }
    }
    if peak < 64 {
        return None;
    }
    let mut rows = [0u64; 64];
    let mut cols = 0;
    let mut area = 0;
    let mut bottom = 0;
    let mut top = h as usize;
    for (y, row) in mask.chunks_exact(w as usize).enumerate() {
        let mut bits = 0u64;
        for (x, &v) in row.iter().enumerate() {
            bits |= u64::from(v >= peak / 2) << x;
        }
        if bits == 0 {
            continue;
        }
        rows[y] = bits;
        area += bits.count_ones();
        cols |= bits;
        top = top.min(y);
        bottom = y + 1;
    }
    let left = cols.trailing_zeros();
    let w = 64 - cols.leading_zeros() - left;
    let h = (bottom - top) as u32;
    if w.min(h) < 4 || w * 6 < h {
        return None;
    }
    if area * 40 >= 39 * w * h {
        return Some(Shape::Bar);
    }
    if w.abs_diff(h) > 1 {
        return None;
    }
    let rows = &rows[top..bottom];
    let right = left + w - 1;
    let side = |x: u32| rows.iter().filter(|&&m| (m >> x) & 1 == 1).count() as u32;
    let solid = rows[rows.len() / 2] >> (left + w / 2) & 1 == 1;
    if !solid
        && rows[0].count_ones().min(rows[rows.len() - 1].count_ones()) * 6 >= w * 5
        && side(left).min(side(right)) * 6 >= h * 5
    {
        return Some(Shape::Square);
    }
    // Require one circular ink annulus or a filled disk. Keep one pixel
    // of radial slack around each boundary for quantization.
    let mut inner = u32::MAX;
    let mut outer = 0;
    let mut hole = 0;
    for (y, row) in rows.iter().enumerate() {
        let y = (2 * y as u32 + 1).abs_diff(h);
        for x in 0..w {
            let rad = y * y + (2 * x + 1).abs_diff(w).pow(2);
            if row >> (left + x) & 1 == 1 {
                outer = outer.max(rad);
                inner = inner.min(rad);
            } else if rad < (w.min(h) - 1).pow(2) {
                hole = hole.max(rad);
            }
        }
    }
    if outer > (w.max(h) + 1).pow(2) || hole > (inner.isqrt() + 2).pow(2) {
        return None;
    }
    if solid {
        Some(Shape::Disk)
    } else if inner * 6 >= w * h {
        Some(Shape::Ring)
    } else {
        None
    }
}

fn neighbor(a: Rect, b: Rect, kind: Shape) -> bool {
    let d = a.x.abs_diff(b.x).max(a.y.abs_diff(b.y));
    let width = a.width.max(b.width);
    let height = a.height.max(b.height);
    if d * 5 < a.width.min(a.height) * 4 || d * 2 > height.max(width) * 6 {
        return false;
    }
    a.width.abs_diff(b.width) <= (width / 6).max(2)
        && (a.height.abs_diff(b.height) <= (height / 6).max(2)
            || (kind == Shape::Bar && a.bottom().abs_diff(b.bottom()) <= 2))
}

pub(super) fn repeated(frame: Frame<'_>, boxes: &[Contour]) -> Vec<Rect> {
    if !(18..=512).contains(&boxes.len()) {
        return vec![];
    }
    // Most text screens have very few geometric primitives. Only a
    // graphics-heavy page justifies linking repeated groups.
    let mut marks = Vec::new();
    for (i, c) in boxes.iter().enumerate() {
        if i == 24 && marks.len() < 4 {
            return vec![];
        }
        if let Some(kind) = shape(frame, c.bounds) {
            marks.push((c.bounds, kind));
        }
    }
    let min = boxes.len().div_ceil(4).max(16);
    if marks.len() < min {
        return vec![];
    }
    // A row of identical letters, bullets or checkbox characters can
    // have equally regular spacing. Require two neighbors and a change
    // in top position from a sloped sequence or a chart's unequal bars.
    let mut supported = Vec::new();
    for &(a, form) in &marks {
        let mut count = 0;
        let mut displaced = false;
        for &(b, other) in &marks {
            if form == other && neighbor(a, b, form) {
                count += 1;
                displaced |= a.y.abs_diff(b.y) * 4 > a.height.max(b.height);
            }
        }
        if count >= 2
            && displaced
            && !boxes.iter().any(|c| {
                let outer = c.bounds;
                outer.x < a.x
                    && outer.y < a.y
                    && outer.right() > a.right()
                    && outer.bottom() > a.bottom()
            })
        {
            supported.push(a);
        }
    }
    if supported.len() < min {
        return vec![];
    }
    // A regular table of identical glyphs is ambiguous. Require evidence
    // at visibly different scales before removing any complete line.
    supported.sort_unstable_by_key(|r| r.height);
    let n = supported.len();
    if supported[n / 10].height * 5 >= supported[n * 9 / 10].height * 4 {
        return vec![];
    }
    supported
}

pub(super) fn explained(line: &Line, marks: &[Rect]) -> bool {
    // A real caption crossing a chart may share its whole envelope.
    // Keep confident, varied text and purely numeric scales.
    if line.confidence >= 0.9 {
        let mut letters = line.text.chars().filter(|ch| ch.is_alphabetic());
        if let Some(first) = letters.next()
            && let Some(second) = letters.find(|&ch| ch != first)
            && letters.any(|ch| ch != first && ch != second)
        {
            return false;
        }
    }
    if line
        .text
        .chars()
        .all(|c| c.is_numeric() || c.is_whitespace())
    {
        return false;
    }
    let r = line.rect;
    let mut area = 0;
    let hit = marks
        .iter()
        .filter_map(|&m| {
            let b = m.intersection(r)?;
            if 4 * b.area() < m.area().min(r.area()) {
                return None;
            }
            area += b.area();
            Some(b)
        })
        .reduce(union);
    area * 5 >= r.area()
        && hit.is_some_and(|b| {
            (b.width + 2).min(r.width) as u64 * (b.height + 2).min(r.height) as u64 * 4
                >= r.area() * 3
        })
}
