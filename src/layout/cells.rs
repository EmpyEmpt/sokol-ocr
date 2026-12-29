//! Single characters and separator marks need surrounding layout
//! evidence before they can stand alone as recognized labels.
use super::{Bounds, Rect, Span, Surface, charge, distance, has_detail, pixel};

// Look for starts of aligned columns. A narrow gutter is empty on
// several rows even if the labels on one row almost touch.
pub(super) fn column_starts(parts: &mut [Span], width: usize) {
    let mut density = vec![0i32; width + 1];
    for s in parts.iter() {
        let b = s.b;
        if b.height() >= 6 {
            density[b.left as usize] += 1;
            density[b.right as usize] -= 1;
        }
    }
    for i in 1..density.len() {
        density[i] += density[i - 1];
    }
    for s in parts {
        let b = s.b;
        let h = b.height();
        if h < 6 || b.left < h {
            continue;
        }
        let x = b.left as usize;
        let inside = density[x..(x + (h / 3) as usize).min(width)]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let before = density[x - (h * 2 / 3) as usize..x - (h / 4) as usize]
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        s.column = inside >= 4 && inside >= before * 3;
    }
}

// A detached character may be an icon or a key label. Require evidence
// of a surrounding control on all four sides before proposing it alone.
pub(super) fn boxed(frame: impl Surface, s: Span) -> Option<Rect> {
    let b = s.b;
    let h = b.height();
    let w = b.width();
    if !(9..=56).contains(&h) || w * 4 < h || w > h || s.ink * 3 < w * h {
        return None;
    }
    if b.left < 3 || b.top < 3 || b.right + 3 >= frame.width() || b.bottom + 3 >= frame.height() {
        return None;
    }
    let bg = pixel(frame, b.left - 2, b.top - 2);
    let x = b.left + w / 2;
    let y = b.top + h / 2;
    let probe = |dx: i32, dy: i32, r: u32| {
        for step in (r + 2)..=(2 * h) {
            let px = x.wrapping_add_signed(dx * step as i32);
            let py = y.wrapping_add_signed(dy * step as i32);
            if px >= frame.width() || py >= frame.height() {
                break;
            }
            if distance(pixel(frame, px, py), bg) >= 11 {
                return step;
            }
        }
        0
    };
    let left = probe(-1, 0, w / 2);
    let right = probe(1, 0, w / 2);
    let up = probe(0, -1, h / 2);
    let down = probe(0, 1, h / 2);
    let shortest = left.min(right).min(up).min(down);
    let longest = left.max(right).max(up).max(down);
    if shortest * 3 < 2 * h
        || longest - shortest > h / 2
        || left.abs_diff(right) > h / 4
        || up.abs_diff(down) > h / 3
    {
        return None;
    }
    Some(b.with_margin())
}

// A shortcut displayed as distinct keycaps needs one crop per key. A
// single crop across the sequence would feed the key borders into the
// recognizer. Lone square glyphs are much more often toolbar icons.
pub(super) fn add_shortcuts(keys: &mut [Rect], lines: &mut Vec<Rect>) {
    crate::incremental::sort_reading_order(keys, |r| *r);
    let mut previous = false;
    for pair in keys.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let h = a.height.max(b.height);
        let rise = (a.y * 2 + a.height).abs_diff(b.y * 2 + b.height);
        let gap = b.x.saturating_sub(a.right());
        let aligned =
            rise * 2 <= h && gap > 0 && gap <= h * 3 && a.height.min(b.height) * 3 >= h * 2;
        if aligned {
            if !previous {
                lines.push(a);
            }
            lines.push(b);
        }
        previous = aligned;
    }
}

pub(super) fn compact(s: Span) -> bool {
    let (w, h) = (s.b.width(), s.b.height());
    (8..=64).contains(&h) && w * 3 >= h && w * 5 <= h * 4 && s.ink * 4 >= w * h
}

// Square brackets and braces can occupy considerably less horizontal
// space than a digit. Avoid selecting an ordinary vertical separator.
fn delimiter(s: Span) -> bool {
    let (w, h) = (s.b.width(), s.b.height());
    (8..=64).contains(&h)
        && s.count == 1
        && w * 5 >= h
        && w * 5 <= h * 3
        && s.runs >= h
        && s.ink * 4 >= w * h
}

pub(super) fn horizontal_mark(s: Span) -> bool {
    let b = s.b;
    s.count == 1
        && s.runs <= b.height() * 2
        && b.height() <= 7
        && b.width() >= 5
        && b.width() >= b.height() * 5 / 2
        && b.width() <= 64
}

// A table often uses a dash as its only value. Require both row and
// column evidence so short horizontal rules elsewhere remain ignored.
fn table_dash(b: Bounds, sorted: &[Span], budget: &mut usize) -> Result<bool, String> {
    let w = b.width();
    let start = sorted.partition_point(|p| p.b.top + 10 * w < b.top);
    let end = sorted.partition_point(|p| p.b.top <= b.top + 10 * w);
    charge(budget, end - start)?;
    let mut row_cells = 0;
    let mut column = false;
    for &p in &sorted[start..end] {
        let a = p.b;
        let h = a.height();
        let dy = (a.top + a.bottom).abs_diff(b.top + b.bottom);
        if horizontal_mark(p) && a.left.abs_diff(b.left) <= 2 && dy >= w * 2 && dy <= w * 20 {
            column = true;
        }
        if !p.strong() || h < 8 || h * 3 < w * 2 || h > 3 * w {
            continue;
        }
        if dy * 2 <= h {
            let gap = b
                .left
                .saturating_sub(a.right)
                .max(a.left.saturating_sub(b.right));
            if gap < 2 * h {
                return Ok(false);
            }
            row_cells += 1;
        } else if dy >= h * 2
            && dy <= h * 14
            && (a.left.abs_diff(b.left) * 3 <= h || a.right.abs_diff(b.right) * 3 <= h)
        {
            column = true;
        }
    }
    Ok(row_cells >= 2 && column)
}

// Measure from the candidate in both directions. The nearest two ticks
// are one interval from an interior label, or one and two from an end.
#[derive(Default)]
struct Axis {
    first: u32,
    second: u32,
    narrow: usize,
    values: usize,
}
impl Axis {
    fn add(&mut self, distance: u32, p: Span) {
        if self.first == 0 || distance < self.first {
            self.second = self.first;
            self.first = distance;
        } else if self.second == 0 || distance < self.second {
            self.second = distance;
        }
        if p.b.width() * 10 <= p.b.height() * 9 {
            self.narrow += 1;
        }
        if p.strong() {
            self.values += 1;
        }
    }
    fn regular(&self, h: u32) -> bool {
        self.second > 0
            && (self.first.abs_diff(self.second) <= h
                || (self.first * 2).abs_diff(self.second) <= h)
    }
}

// Touching digits can close a counter and form a single contour.
fn dense_pair(s: Span) -> bool {
    let b = s.b;
    let (w, h) = (b.width(), b.height());
    s.count == 1
        && (9..=24).contains(&h)
        && w * 10 >= h * 11
        && w * 10 <= 17 * h
        && s.ink * 2 >= w * h
        && s.runs * 2 >= 3 * w
}

// A chart axis, a numeric table column or a calendar can contain only
// isolated digits. Unlike an editor gutter, ticks often sit several text
// heights apart. Look for repeated alignment at a consistent font size.
fn aligned_cell(s: Span, sorted: &[Span], budget: &mut usize) -> Result<bool, String> {
    let b = s.b;
    let (w, h) = (b.width(), b.height());
    if !(6..=64).contains(&h)
        || w * 4 < h
        || (w * 2 > 3 * h && !dense_pair(s))
        || s.ink * 4 < w * h
        || s.runs < h
    {
        return Ok(false);
    }
    let start = sorted.partition_point(|p| p.b.top + 36 * h < b.top);
    let end = sorted.partition_point(|p| p.b.top <= b.top + 36 * h);
    charge(budget, end - start)?;
    let mut row = Axis::default();
    let mut col = Axis::default();
    let mut right = Axis::default();
    let mut titles = 0;
    let mut heading = false;
    let dense = h >= 11 && w.abs_diff(h) * 8 <= h && s.ink * 5 >= 3 * w * h && s.runs * 12 >= w * h;
    let mut dashes = 0;
    for &p in &sorted[start..end] {
        let a = p.b;
        let dy = (b.top + b.bottom).abs_diff(a.top + a.bottom);
        let dx = (b.left + b.right).abs_diff(a.left + a.right);
        let gap = a
            .left
            .saturating_sub(b.right)
            .max(b.left.saturating_sub(a.right));
        // A glyph-sized island close to a normal label is commonly a
        // sidebar icon. A repeated column of such icons is not an axis.
        if dy < h
            && (dy > 0 || dx > 0)
            && (gap < h || (w * 10 > 9 * h && gap * 2 < 3 * h))
            && p.strong()
            && a.width() * 2 >= 3 * h
        {
            return Ok(false);
        }
        // An initial or logo can be centered next to a two-line card
        // title, outside either line's own vertical bounds.
        if a.left > b.right
            && gap <= 3 * h
            && dy * 2 <= 5 * h
            && a.width() * 2 >= 3 * h
            && p.strong()
        {
            titles += 1;
            if titles >= 2 {
                return Ok(false);
            }
        }
        // A single dense square character can stand above a longer
        // subtitle. Require aligned starts and a smaller body size.
        if dense
            && p.strong()
            && a.left.abs_diff(b.left) * 4 <= h
            && a.top >= b.bottom
            && a.top - b.bottom <= h
            && a.width() >= 2 * h
            && a.height() < h
        {
            heading = true;
        }
        let close_x =
            dx <= h / 2 || b.right.abs_diff(a.right) * 5 <= h || b.left.abs_diff(a.left) * 5 <= h;
        if close_x && dy >= 2 * h && horizontal_mark(p) && a.width().abs_diff(h) * 2 <= h {
            dashes += 1;
        }
        if a.height().abs_diff(h) * 4 > h
            || a.width() * 4 < h
            || a.width() > 4 * h
            || p.ink * 5 < a.width() * a.height()
            || p.runs < a.height()
        {
            continue;
        }
        if close_x && dy >= 2 * h {
            col.add(dy, p);
            if b.right.abs_diff(a.right) * 5 <= h {
                right.add(dy, p);
            }
        }
        if dy <= h / 2 && (4 * h..=210 * h).contains(&dx) && a.width() <= 2 * h {
            row.add(dx, p);
        }
    }
    // A compact table can have no single digits. Independent periodic
    // alignment along both axes is stronger evidence than width alone.
    let grid = dense_pair(s) && row.regular(h) && col.regular(h);
    if w * 2 > 3 * h {
        return Ok(grid);
    }
    Ok(heading
        || grid
        || (col.regular(h) && (col.narrow >= 2 || col.values >= 2 || (w < h && col.narrow >= 1)))
        || (row.regular(h)
            && (row.narrow >= 2 || (row.narrow >= 1 && (col.values > 0 || col.narrow > 0))))
        || (right.regular(h) && right.values >= 2 && w < h)
        || (dashes > 0 && col.values > 0))
}

// Detect single-character code lines by vertical context. A gutter has
// regularly spaced, right-aligned digits. A closing delimiter is narrow,
// with other text at the same or a deeper indentation on a nearby line.
pub(super) fn isolated(
    frame: impl Surface,
    sorted: &[Span],
    budget: &mut usize,
) -> Result<Vec<Rect>, String> {
    let mut singles = Vec::new();
    for &s in sorted {
        let b = s.b;
        let h = b.height();
        if horizontal_mark(s) && s.ink * 2 >= b.width() * h && table_dash(b, sorted, budget)? {
            singles.push(b.with_margin());
        }
        if (b.width() * 2 <= 3 * h || dense_pair(s))
            && !s.label(frame)
            && (h >= 10 || has_detail(frame, b))
            && aligned_cell(s, sorted, budget)?
        {
            singles.push(b.with_margin());
            continue;
        }
        let short = compact(s);
        let narrow = delimiter(s);
        if !short && !narrow {
            continue;
        }
        let start = sorted.partition_point(|p| p.b.top + 3 * h < b.top);
        let end = sorted.partition_point(|p| p.b.top <= b.top + 3 * h);
        charge(budget, end - start)?;
        let mut gutter = false;
        let mut bracket = false;
        let mut attached = false;
        for &p in &sorted[start..end] {
            let a = p.b;
            if a.height() * 3 < h * 2 || a.height() * 2 > h * 3 {
                continue;
            }
            let dy = (a.top + a.bottom).abs_diff(b.top + b.bottom);
            if dy < 2 * h {
                if p.strong() && dy < h && a.left <= b.right + 2 * h && a.right + h >= b.left {
                    attached = true;
                }
            } else if dy <= 5 * h {
                if short && compact(p) && a.right.abs_diff(b.right) * 4 <= h {
                    gutter = true;
                }
                if narrow && dy <= 4 * h {
                    // Closing a nested block can leave several lines of
                    // nothing but delimiters, each one indent farther left.
                    let stair = delimiter(p)
                        && a.height().abs_diff(h) * 6 <= h
                        && a.width().abs_diff(b.width()) * 6 <= h
                        && (h..=4 * h).contains(&a.left.abs_diff(b.left));
                    let body = (a.width() > 2 * h || p.strong())
                        && a.left + h / 3 >= b.left
                        && a.left <= b.left + 4 * h;
                    bracket |= stair || body;
                }
            }
        }
        if !attached && (gutter || bracket) {
            singles.push(b.with_margin());
        }
    }
    Ok(singles)
}

// Fixed point keeps decimal progressions exact, including comma decimals.
// At most nine digits on the screen, at most nine after the point.
fn tick_value(text: &str) -> Option<u64> {
    let (a, b) = text.split_once(['.', ',']).unwrap_or((text, ""));
    if a.len() + b.len() > 9 {
        return None;
    }
    let mut value = 0u64;
    for c in a.bytes().chain(b.bytes()) {
        if !c.is_ascii_digit() {
            return None;
        }
        value = value * 10 + u64::from(c - b'0');
    }
    (value > 0).then(|| value * 10u64.pow(9 - b.len() as u32))
}

// O and 0 can have the same silhouette. Check the three closest ticks
// above the candidate. Their positions must be evenly spaced and their
// values must extrapolate to exactly zero.
fn chart_origin(lines: &[crate::Line], origin: Rect) -> bool {
    let h = origin.height;
    if h < 6 || origin.width > h {
        return false;
    }
    let mut ticks = [(u32::MAX, ""); 3];
    for line in lines {
        let b = line.rect;
        if b.right().abs_diff(origin.right()) * 4 > h || b.height.abs_diff(h) * 3 > h {
            continue;
        }
        let dy = (origin.y * 2 + h).saturating_sub(b.y * 2 + b.height);
        if dy < 3 * h || dy > 128 * h {
            continue;
        }
        let i = ticks.partition_point(|&(d, _)| d <= dy);
        if i < ticks.len() {
            ticks[i..].rotate_right(1);
            ticks[i] = (dy, &line.text);
        }
    }
    let [(step, first), (d2, second), (d3, third)] = ticks;
    if d3 == u32::MAX || d2.abs_diff(2 * step) > h / 2 || d3.abs_diff(3 * step) > h / 2 {
        return false;
    }
    tick_value(first)
        .is_some_and(|n| tick_value(second) == Some(2 * n) && tick_value(third) == Some(3 * n))
}

fn replace_symbol(line: &mut crate::Line, symbol: char) {
    line.text.clear();
    line.text.push(symbol);
    if let [word] = line.words.as_mut_slice() {
        word.text.clone_from(&line.text);
    }
}

// A standalone glyph can lose its scale and numeric context when
// cropped. Use neighboring cells only for nonliteral whole-page reads.
pub(crate) fn resolve_cells(lines: &mut [crate::Line]) {
    for i in 0..lines.len() {
        let b = lines[i].rect;
        if matches!(lines[i].text.as_str(), "O" | "О")
            && lines[i].confidence < 0.9
            && chart_origin(lines, b)
        {
            replace_symbol(&mut lines[i], '0');
            continue;
        }
        // An isolated dash has no cap height in its crop. The recognizer stretches
        // the stroke to a full line and loses the distinction between an em dash
        // and a hyphen. Recover that scale from the other cells in the same row.
        // The detector only proposes a lone short rule after checking table context.
        if b.height > 7
            || b.width < 5
            || b.width < 3 * b.height
            || !matches!(lines[i].text.as_str(), "-" | "−" | "–")
        {
            continue;
        }
        let mut heights = 0;
        let mut count = 0;
        for line in lines.iter() {
            let a = line.rect;
            let dy = (a.y * 2 + a.height).abs_diff(b.y * 2 + b.height);
            if a.height >= 8
                && a.width >= 2 * a.height
                && dy * 2 <= a.height
                && a.height * 3 >= 2 * b.width
                && a.height <= 3 * b.width
            {
                heights += a.height;
                count += 1;
            }
        }
        // Descenders and the antialias margin can add some height to the
        // reference cells. A hyphen is typically under half an em wide.
        if count >= 2 && b.width * 8 * count >= heights * 7 {
            replace_symbol(&mut lines[i], '—');
        }
    }
}
