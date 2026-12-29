//! Distinguish letter strokes from control borders, icons, and plots.
use super::{Bounds, Rect, Span, Surface, distance, pixel};
use crate::preprocess::photo;

// A status badge can sit close enough to a label to look like another
// word. Compare two short columns of background inside the gap.
// Distinct flat fills identify separate controls even if the border
// contrast is too low to appear as a continuous edge.
pub(super) fn different_surfaces(frame: impl Surface, a: Bounds, b: Bounds) -> bool {
    let gap = b.left.saturating_sub(a.right);
    if gap < 5 || gap * 2 < a.height().max(b.height()) {
        return false;
    }
    let top = a.top.max(b.top);
    let h = a.bottom.min(b.bottom).saturating_sub(top);
    if h < 5 {
        return false;
    }
    let l = a.right + gap / 4;
    let r = b.left - 1 - gap / 4;
    let left = pixel(frame, l, top + h / 3);
    let right = pixel(frame, r, top + h / 3);
    distance(left, right) >= 10
        && distance(left, pixel(frame, l, top + h * 2 / 3)) < 8
        && distance(right, pixel(frame, r, top + h * 2 / 3)) < 8
}

// Look for a distinct, thin separator or a colored symbol immediately
// before a label. A literal pipe has the same contrast as the surrounding
// text. A column divider is usually dimmer and a file icon is chromatic.
pub(super) fn separate_control(frame: impl Surface, s: Span, next: Span) -> bool {
    let a = s.b;
    let b = next.b;
    let gap = b.left.saturating_sub(a.right);
    if gap < 2 {
        return false;
    }
    if different_surfaces(frame, a, b) {
        return true;
    }
    let h = a.height().max(b.height());
    if !(7..=64).contains(&h) || gap * 6 < h || b.height() * 2 < h || a.height() * 2 < h {
        return false;
    }
    let divider = |s: Span| s.count == 1 && s.b.width() * 5 <= s.b.height();
    let icon = s.count == 1 && a.width() * 3 >= a.height() * 2 && a.width() * 2 <= a.height() * 3;
    let inset = icon && b.width() >= h * 2 && gap * 5 >= h * 2 && gap <= h && a.top > b.top + 1;
    let close_icon = icon && (gap * 2 <= h || (gap <= h && a.width() >= a.height()));
    // Thin operators can be fainter than the following word solely
    // because their diagonals are antialiased. Across an unusually
    // wide gap, require repeated strokes within the proposed icon.
    let separate_icon =
        icon && h >= 9 && gap * 2 >= h && (gap <= h || s.runs * 3 >= 4 * a.height());
    if !close_icon && !inset && !separate_icon && !divider(s) && !divider(next) {
        return false;
    }
    // A small sample on each side of the gap estimates the strongest
    // stroke against the common background. Bound the work on long lines.
    let bg = pixel(
        frame,
        a.right + gap / 2,
        (a.top.max(b.top) + a.bottom.min(b.bottom)) / 2,
    );
    let sample = |x1: u32, x2: u32, r: Bounds| {
        let mut best = 0;
        let mut fg = bg;
        for y in (r.top..r.bottom).step_by(r.height().div_ceil(16) as usize) {
            for x in x1..x2 {
                let p = pixel(frame, x, y);
                let d = distance(p, bg);
                if d > best {
                    best = d;
                    fg = p;
                }
            }
        }
        let chroma = fg[0].max(fg[1]).max(fg[2]) - fg[0].min(fg[1]).min(fg[2]);
        (u32::from(best), chroma)
    };
    let (left, left_chroma) = sample(a.left.max(a.right.saturating_sub(12)), a.right, a);
    let (right, right_chroma) = sample(b.left, b.right.min(b.left + 12), b);
    // Hollow UI icons often share the text baseline. Require an actual
    // blank gutter and a weaker fill before separating one from a label.
    // Wide spacing alone is common between initials or currency symbols.
    if separate_icon && left + 30 < right && left * 5 < right * 4 {
        let middle = a.right + gap / 2;
        if (a.top.max(b.top)..a.bottom.min(b.bottom))
            .all(|y| distance(bg, pixel(frame, middle, y)) < 18)
        {
            return true;
        }
    }
    // In a sidebar, a chevron often sits below the cap line with more
    // space before its label than a typical letter. Preserve operators
    // and syntax coloring where the size or spacing is ambiguous.
    let chevron = inset
        && left_chroma < 40
        && right_chroma < 40
        && (left * 2 < right || (a.width() * 3 >= h * 2 && a.width() >= a.height()));
    (divider(s) && left * 2 < right)
        || (divider(next) && right * 2 < left)
        || (close_icon && left_chroma > 80 && right_chroma < 40)
        || chevron
}

// Some connected scripts form a whole word in one compact outline,
// much like a switch. Look for letters joined along a baseline or
// headline, with separate strokes on more than one scanline.
pub(super) fn connected_word(frame: impl Surface, b: Bounds) -> bool {
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let mut rows = 0;
    let mut longest = 0;
    for y in b.top..b.bottom {
        let mut width = 0;
        let mut runs = 0;
        for x in b.left..b.right {
            if distance(pixel(frame, x, y), bg) >= 40 {
                runs += u32::from(width == 0);
                width += 1;
                longest = longest.max(width);
            } else {
                width = 0;
            }
        }
        rows += u32::from(runs >= 3);
        if rows >= 2 && longest * 5 >= b.width() * 3 {
            return true;
        }
    }
    false
}

// An anti-aliased thumbnail can have the same box height as small but
// legible native text. Only for tiny rows, require actual sharp strokes.
pub(super) fn has_detail(frame: impl Surface, b: Bounds) -> bool {
    let mut strong = 0;
    for y in b.top..b.bottom {
        let mut last = 0;
        let mut alpha = 0;
        for (i, x) in (b.left - 1..=b.right).enumerate() {
            let p = frame.pixel(x, y);
            let val = u16::from(p[0]) + 2 * u16::from(p[1]) + u16::from(p[2]);
            if i > 0
                && (p[3].abs_diff(alpha) >= 56
                    || (p[3].max(alpha) >= 56 && val.abs_diff(last) >= 4 * 56))
            {
                strong += 1;
            }
            alpha = p[3];
            last = val;
        }
    }
    strong
        >= if !(8..=32).contains(&b.height()) {
            b.width() * 2
        } else {
            b.width()
        }
}

// A thumbnail and a sparkline can both form one wide connected outline.
// The former reaches all four sides of its rectangle, the latter crosses
// most columns in one thin stroke. Text has gaps or taller strokes.
pub(super) fn graphic(frame: impl Surface, s: Span) -> bool {
    let b = s.b;
    let (w, h) = (b.width(), b.height());
    if w < h || h < 11 {
        return false;
    }
    if h >= 32 {
        let edge = |x, y, dx, dy| distance(pixel(frame, x, y), pixel(frame, dx, dy)) >= 20;
        let mut hits = 0;
        for i in 1..=4 {
            let x = b.left + w * i / 5;
            let y = b.top + h * i / 5;
            hits += u32::from(edge(x, b.top - 1, x, b.top + 1));
            hits += u32::from(edge(x, b.bottom, x, b.bottom - 2));
            hits += u32::from(edge(b.left - 1, y, b.left + 1, y));
            hits += u32::from(edge(b.right, y, b.right - 2, y));
        }
        if hits >= 13 {
            return true;
        }
    }
    if w < 2 * h || s.ink * 2 > w * h || (s.runs > 3 * w && s.ink * 4 > w * h) {
        return false;
    }
    let mut thin = 0;
    for i in 0..16 {
        let x = b.left + (2 * i + 1) * w / 32;
        let bg = pixel(frame, x, b.top - 1);
        let marked = |&y: &u32| distance(pixel(frame, x, y), bg) >= 26;
        if let Some(first) = (b.top..b.bottom).find(marked)
            && let Some(last) = (first..b.bottom).rfind(marked)
            && (last - first) * 3 < h
        {
            thin += 1;
        }
    }
    // A connected word may have a long thin baseline below several
    // short strokes. A graph trace has no repeated letter strokes.
    thin >= 13
        && !(s.ink >= 4 * w
            && ((s.runs >= 2 * h && connected_word(frame, b))
                || (w <= 4 * h && h <= 24 && s.runs * 2 >= 3 * h && bridged_word(frame, b))))
}

// Curved writing can carry short stems and a baseline split across
// multiple letter bodies. Unlike a single-valued chart line, it fills
// most of one row and crosses a column at two separate heights.
fn bridged_word(frame: impl Surface, b: Bounds) -> bool {
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let broad = (b.top..b.bottom).any(|y| {
        let ink = (b.left..b.right)
            .filter(|&x| distance(bg, pixel(frame, x, y)) >= 40)
            .count() as u32;
        ink * 3 >= 2 * b.width()
    });
    broad && crosses_twice(frame, b)
}

// A sparkline can cross a row repeatedly, but usually only once
// in any column, regardless of the thickness of the stroke.
pub(super) fn crosses_twice(frame: impl Surface, b: Bounds) -> bool {
    let bg = pixel(frame, b.left - 1, b.top - 1);
    (b.left..b.right).any(|x| {
        let mut seen = false;
        let mut last = false;
        for y in b.top..b.bottom {
            let ink = distance(bg, pixel(frame, x, y)) >= 40;
            if ink && seen && !last {
                return true;
            }
            seen |= ink;
            last = ink;
        }
        false
    })
}

// A shallow connected word can resemble a line chart in a vertical
// projection. Check for stems spread across the width on several
// rows. Restrict this exception to plain backgrounds and compact areas.
pub(super) fn stems(frame: impl Surface, b: Bounds) -> bool {
    let (w, h) = (b.width(), b.height());
    if h > 60 || w > 1024 {
        return false;
    }
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let mut margins = 0;
    for i in 0..10 {
        let x = b.left + (2 * i + 1) * w / 20;
        margins += u32::from(
            distance(bg, pixel(frame, x, b.top - 1)) < 14
                && distance(bg, pixel(frame, x, b.bottom)) < 14,
        );
    }
    if margins < 8 {
        return false;
    }
    let mut rows = 0;
    for y in b.top..b.bottom {
        let mut last = false;
        let mut strokes = 0;
        let mut left = b.right;
        let mut right = b.left;
        for x in b.left..b.right {
            let marked = distance(bg, pixel(frame, x, y)) >= 40;
            if marked {
                strokes += u32::from(!last);
                left = left.min(x);
                right = x + 1;
            }
            last = marked;
        }
        if strokes >= 3 && 2 * (right - left) >= w {
            rows += 1;
        }
    }
    rows * 4 >= h
}

// A grid button is made of four outlined squares. At high DPI it can
// produce two identical rows that look like the letters "oo". In either
// case a scan through each pair crosses exactly four sides.
fn grid_icon(frame: impl Surface, b: Bounds) -> bool {
    let (w, h) = (b.width(), b.height());
    if !(10..=64).contains(&h) || w.abs_diff(h) * 5 > h {
        return false;
    }
    let bg = pixel(frame, b.left - 1, b.top - 1);
    let runs = |length, x, y, dx, dy| {
        let mut last = false;
        let mut count = 0;
        for i in 0..length {
            let ink = distance(pixel(frame, x + i * dx, y + i * dy), bg) >= 30;
            if ink && !last {
                count += 1;
            }
            last = ink;
        }
        count
    };
    [1, 3].into_iter().all(|i| {
        runs(w, b.left, b.top + i * h / 4, 1, 0) == 4
            && runs(h, b.left + i * w / 4, b.top, 0, 1) == 4
    })
}

pub(super) fn remove_grids(frame: impl Surface, parts: &mut Vec<Span>) {
    for i in 0..parts.len() {
        let a = parts[i].b;
        if parts[i].count == 1 && grid_icon(frame, a) {
            parts[i].count = 0;
        } else if parts[i].count == 2
            && a.width() >= 2 * a.height()
            && let Some(next) = parts.get_mut(i + 1)
        {
            let b = next.b;
            if next.count == 2
                && b.left == a.left
                && b.right == a.right
                && b.height() == a.height()
                && b.top >= a.bottom
                && grid_icon(
                    frame,
                    Bounds {
                        bottom: b.bottom,
                        ..a
                    },
                )
            {
                next.count = 0;
                parts[i].count = 0;
            }
        }
    }
    parts.retain(|p| p.count > 0);
}

// Pull back a connected texture contour that overruns the foreground.
// Scan in from the edges. Most candidates already touch all four sides.
fn tighten(frame: impl Surface, r: Rect, ink: photo::Ink) -> Rect {
    if r.height < 10 || r.width < 2 * r.height || r.area() > 65536 {
        return r;
    }
    let marked = |x, y| ink.signal(frame.pixel(x, y)) > ink.range / 2;
    let column = |&x: &u32| (r.y..r.bottom()).any(|y| marked(x, y));
    let Some(x0) = (r.x..r.right()).find(column) else {
        return r;
    };
    let x1 = (x0..r.right()).rfind(column).unwrap() + 1;
    let row = |&y: &u32| (x0..x1).any(|x| marked(x, y));
    let y0 = (r.y..r.bottom()).find(row).unwrap();
    let y1 = (y0..r.bottom()).rfind(row).unwrap() + 1;
    let h = y1 - y0;
    let w = x1 - x0;
    if h < 7 || w < 2 * h || (h * 4 > r.height * 3 && w * 4 > r.width * 3) {
        return r;
    }
    // A dim suffix in a second color still carries repeated sharp edges.
    for (a, b) in [(r.x, x0), (x1, r.right())] {
        let width = b - a;
        if width < h / 2 {
            continue;
        }
        let mut edges = 0;
        for x in a..b {
            for y in y0..y1 {
                edges += u32::from(distance(frame.pixel(x - 1, y), frame.pixel(x, y)) > 55);
                if edges > width {
                    return r;
                }
            }
        }
    }
    let count = (y0..y1)
        .map(|y| (x0..x1).filter(|&x| marked(x, y)).count() as u32)
        .sum::<u32>();
    if count * 10 < w * h || count * 2 > w * h {
        return r;
    }
    Rect::new(x0 - 1, y0 - 1, w + 2, h + 2)
}

// A photograph can leave clusters of short irregular edges. A text
// overlay adds repeated strokes in a consistent foreground color.
// Restrict the extra scan to uneven backgrounds or large thumbnails.
enum Candidate {
    Label,
    Background,
    Overlay(Rect, photo::Ink),
}

fn classify(frame: impl Surface, b: Rect) -> Candidate {
    let (w, h) = (b.width, b.height);
    if w < 7
        || h < 3
        || b.x == 0
        || b.y == 0
        || b.right() >= frame.width()
        || b.bottom() >= frame.height()
    {
        return Candidate::Label;
    }
    // The usual case is a flat fill. Share these samples with the
    // existing sharp-edge check and skip the histogram on plain labels.
    let mut matched = 0;
    let mut varied = 0;
    let mut bottom = 0;
    let mut strong = false;
    let base = frame.pixel(b.x, b.y - 1);
    for i in 0..12 {
        let x = b.x + (2 * i + 1) * w / 24;
        let a = frame.pixel(x, b.y - 1);
        let z = frame.pixel(x, b.bottom());
        if a == z && a == base && h < 48 {
            matched += 1;
            continue;
        }
        let delta = distance(a, z);
        let change = delta.max(distance(a, base));
        varied += u32::from(change > 7);
        strong |= change >= 45;
        matched += u32::from(delta <= 14);
        if h >= 48 && w >= 2 * h && distance(z, frame.pixel(x, b.bottom() - 1 - h / 16)) > 50 {
            bottom += 1;
        }
    }
    // A filled area chart typically rests on a solid baseline.
    if bottom >= 11 {
        return Candidate::Background;
    }
    // A very thin reflected highlight can have smooth immediate margins.
    // Probe outside its own height before treating it as punctuation.
    if h < 8 && varied == 0 && b.y >= 6 && b.bottom() + 6 < frame.height() {
        for i in 0..12 {
            let x = b.x + (2 * i + 1) * w / 24;
            varied +=
                u32::from(distance(frame.pixel(x, b.y - 6), frame.pixel(x, b.bottom() + 5)) >= 14);
        }
    }
    if w >= 8 && h >= 8 && (matched < 7 || h >= 64) && incoherent(frame, b) {
        return Candidate::Background;
    }
    // A weak mark in a noisy margin may be a reflection. Require the
    // extreme ink colors to separate from the surrounding image.
    if varied > 0
        && (h < 8 || w < h || photo::uneven(frame, b))
        && let Some(ink) = photo::estimate(frame, b)
    {
        if ink.range < 72 && (h <= 7 || (w < 4 * h && (varied >= 3 || w < h) && h <= 22)) {
            return Candidate::Background;
        }
        if ink.range >= 80 && (8..=96).contains(&h) && w >= h {
            let rect = if varied >= 3 && strong {
                tighten(frame, b, ink)
            } else {
                b
            };
            return Candidate::Overlay(rect, ink);
        }
    }
    Candidate::Label
}

fn incoherent(frame: impl Surface, b: Rect) -> bool {
    let mut light = [0u32; 16];
    let mut dark = [0u32; 16];
    let step = b.width.div_ceil(192);
    let mut columns = 0u32;
    let mut edges = 0u32;
    let bucket = |p: [u8; 4]| (p[0] as usize + 2 * p[1] as usize + p[2] as usize) >> 6;
    for x in (b.x..=b.right()).step_by(step as usize) {
        let before = edges;
        for y in b.y..b.bottom() {
            let a = pixel(frame, x - 1, y);
            let z = pixel(frame, x, y);
            if distance(a, z) >= 55 {
                let (u, v) = (bucket(a), bucket(z));
                light[u.max(v)] += 1;
                dark[u.min(v)] += 1;
                edges += 1;
            }
        }
        columns += u32::from(edges != before);
    }
    let repeated = |hist: &[u32]| hist.windows(2).map(|p| p[0] + p[1]).max().unwrap_or(0);
    let width = b.width.div_ceil(step);
    edges < width || columns * 3 < width || repeated(&light).max(repeated(&dark)) * 8 < 3 * edges
}

// Edges from a window behind translucent video captions can connect
// straight through the letters. Follow the line in its original ink,
// measuring empty runs and rejecting structures crossing both margins.
fn continue_line(frame: impl Surface, b: Rect, ink: photo::Ink, right: bool) -> Rect {
    let h = b.height;
    let limit = (if right {
        frame.width() - b.right()
    } else {
        b.x
    })
    .min(h * 12);
    if limit < h / 3 {
        return b;
    }
    let column = |i| if right { b.right() + i } else { b.x - 1 - i };
    let above = b.y.saturating_sub(2);
    let below = (b.bottom() + 1).min(frame.height() - 1);
    let first = if right { b.right() - 1 } else { b.x };
    // A different background on one side of the crop explains why
    // detection broke there. Ordinary spaces need no expansion.
    let changes = |y| {
        let start = frame.pixel(first, y);
        (0..limit.min(2 * h)).any(|i| distance(frame.pixel(column(i), y), start) > 20)
    };
    if !changes(above) && !changes(below) {
        return b;
    }
    let top = b.y.saturating_sub(h / 2);
    let bottom = (b.bottom() + h / 2).min(frame.height() - 1);
    let on = |x, y| ink.signal(frame.pixel(x, y)) > ink.range - ink.range / 3;
    // Keep the extension's own bounds until it has passed the icon check.
    let mut first_y = bottom;
    let mut last_y = top;
    let mut gap = 0;
    let mut growth = 0;
    let mut leading_gap = 0;
    let mut support = 0;
    let mut tall = 0;
    for i in 0..limit {
        let x = column(i);
        let mut count = 0;
        if !on(x, top) && !on(x, bottom) {
            for y in top + 1..bottom {
                if on(x, y) {
                    first_y = first_y.min(y);
                    last_y = last_y.max(y + 1);
                    count += 1;
                }
            }
        }
        if count > 0 {
            if support == 0 {
                leading_gap = i;
            }
            growth = i + 1;
            support += 1;
            tall += u32::from(count * 4 >= h);
            gap = 0;
        } else {
            gap += 1;
            if gap * 4 > 3 * h {
                break;
            }
        }
    }
    if growth < h / 3 || growth == limit || support * 3 < growth || tall * 8 < growth {
        return b;
    }
    // A disconnected round marker can share a color channel with
    // lettering. Don't undo the layout pass by extending across a space
    // onto a single hollow square or disk. A matching text color
    // and cap height can also mean a legitimate capital letter.
    let width = growth - leading_gap;
    let height = last_y - first_y;
    if leading_gap * 2 >= h && width.abs_diff(height) * 4 <= height && support == width {
        let cy = (first_y + last_y) / 2;
        let cx = column(leading_gap + width / 2);
        if !on(cx, cy)
            && on(cx, first_y)
            && on(cx, last_y - 1)
            && on(column(leading_gap), cy)
            && on(column(growth - 1), cy)
        {
            // Compare the strongest ink near each side of the gap.
            // A colored badge may be the same size as a line with descenders.
            let strongest = |start: u32, end: u32| {
                (start..end)
                    .flat_map(|x| (first_y..last_y).map(move |y| frame.pixel(x, y)))
                    .max_by_key(|&p| ink.signal(p))
            };
            let marker = column(leading_gap).min(column(growth - 1));
            let x = if right {
                b.right().saturating_sub(h).max(b.x)
            } else {
                b.x
            };
            if height > h
                || strongest(marker, marker + width)
                    .zip(strongest(x, (x + h).min(b.right())))
                    .is_some_and(|(a, b)| distance(a, b) >= 26)
            {
                return b;
            }
        }
    }
    let x = if right { b.x } else { b.x - growth };
    let start = b.y.min(first_y);
    Rect::new(x, start, b.width + growth, b.bottom().max(last_y) - start)
}

pub(super) fn refine(
    frame: impl Surface,
    lines: &mut Vec<Rect>,
    budget: &mut usize,
) -> Result<(), String> {
    let mut overlays = Vec::new();
    let mut removed = false;
    for (i, r) in lines.iter_mut().enumerate() {
        match classify(frame, *r) {
            Candidate::Label => {}
            Candidate::Background => {
                r.width = 0;
                removed = true;
            }
            Candidate::Overlay(rect, ink) => {
                *r = rect;
                overlays.push((i, ink));
            }
        }
    }

    // Keep indices stable when a single recovered line covers a second
    // fragment. Reject a partial overlap with an unrelated label.
    let mut covered = Vec::new();
    'next: for (i, ink) in overlays {
        let a = lines[i];
        if a.width == 0 {
            continue;
        }
        let left = continue_line(frame, a, ink, false);
        let mut b = continue_line(frame, left, ink, true);
        if a == b {
            continue;
        }
        super::charge(budget, lines.len())?;
        covered.clear();
        for (j, &r) in lines.iter().enumerate() {
            if i == j || r.width == 0 {
                continue;
            }
            if let Some(overlap) = b.intersection(r) {
                let close = a.right() + a.height / 2 > r.x && r.right() + a.height / 2 > a.x;
                if close || overlap.area() * 4 < r.area() * 3 {
                    continue 'next;
                }
                let x = b.x.min(r.x);
                let y = b.y.min(r.y);
                b = Rect::new(
                    x,
                    y,
                    b.right().max(r.right()) - x,
                    b.bottom().max(r.bottom()) - y,
                );
                covered.push(j);
            }
        }
        lines[i] = b;
        removed |= !covered.is_empty();
        for &j in &covered {
            lines[j].width = 0;
        }
    }
    if removed {
        lines.retain(|b| b.width > 0);
    }
    Ok(())
}
// Crossing traces can form one connected outline that spans a chart.
// Size and stroke density alone also fit large connected scripts.
// Look for two small ticks beside the plot, aligned on their right.
pub(super) fn remove_plots(parts: &mut Vec<Span>, budget: &mut usize) -> Result<(), String> {
    let mut removed = false;
    for i in 0..parts.len() {
        let s = parts[i];
        let b = s.b;
        let (w, h) = (b.width(), b.height());
        if h < 64 || 2 * w < 3 * h || s.ink * 4 >= w * h || s.count != 1 {
            continue;
        }
        // The preceding horizontal sweep left spans ordered by x.
        let start = parts[..i].partition_point(|p| p.b.left + 2 * h < b.left);
        super::charge(budget, i - start)?;
        let mut tick = None;
        for p in &parts[start..i] {
            let a = p.b;
            let size = a.height();
            if size < 6
                || size * 4 > h
                || a.width() > 4 * size
                || a.width() * 4 < size
                || a.right >= b.left
                || b.left - a.right > 4 * size
                || a.top > b.bottom + 2 * size
                || a.bottom + 2 * size < b.top
            {
                continue;
            }
            if let Some((right, top, prior)) = tick
                && a.right.abs_diff(right) * 3 <= size
                && a.top.abs_diff(top) >= 2 * size
                && size.abs_diff(prior) * 3 <= size
            {
                parts[i].count = 0;
                removed = true;
                break;
            }
            tick = Some((a.right, a.top, size));
        }
    }
    if removed {
        parts.retain(|p| p.count > 0);
    }
    Ok(())
}
