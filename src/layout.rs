//! Find horizontal UI labels directly in a strided RGBA frame. Color
//! boundaries become glyphs, then tightly spaced words, then complete lines.
//! Keep punctuation through the last join; it can span a wider word gap.

use crate::{Frame, Rect};

/// The usual frame is borrowed directly. A compact image instead expands
/// consecutive row pairs into scratch, keeping layout global across bands.
pub(crate) trait Surface: Copy {
    fn width(self) -> u32;
    fn height(self) -> u32;
    fn pixel(self, x: u32, y: u32) -> [u8; 4];
    // Called in ascending order, starting at y = 1.
    fn pair<'a>(&'a self, y: u32, scratch: &'a mut [Vec<u8>; 2]) -> (&'a [u8], &'a [u8]);
}

impl Surface for Frame<'_> {
    fn width(self) -> u32 {
        self.width
    }
    fn height(self) -> u32 {
        self.height
    }
    fn pixel(self, x: u32, y: u32) -> [u8; 4] {
        let i = y as usize * self.stride + x as usize * 4;
        self.pixels[i..i + 4].try_into().unwrap()
    }
    fn pair<'a>(&'a self, y: u32, _: &'a mut [Vec<u8>; 2]) -> (&'a [u8], &'a [u8]) {
        let start = (y as usize - 1) * self.stride;
        let width = self.width as usize * 4;
        let upper = &self.pixels[start..start + width];
        let start = start + self.stride;
        (upper, &self.pixels[start..start + width])
    }
}

const MAX_HEIGHT: u32 = 200;
pub(crate) const TOO_COMPLEX: &str = "Too many edge fragments. Read a smaller region.";

// A normal UI frame needs far fewer comparisons. Limit degenerate layouts,
// such as a fine dot pattern filling a very tall viewport, without returning
// a partial list of proposals.
fn charge(budget: &mut usize, work: usize) -> Result<(), String> {
    *budget = budget.checked_sub(work).ok_or(TOO_COMPLEX)?;
    Ok(())
}

mod cells;
mod edges;
mod field_model;
mod fields;
mod graphics;
mod marks;
mod paragraphs;

use cells::horizontal_mark;
pub(crate) use cells::resolve_cells;
pub(crate) use edges::EdgeMask;
use graphics::{connected_word, has_detail, separate_control};

#[derive(Default, Debug, Clone, Copy)]
struct Bounds {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl Bounds {
    fn width(self) -> u32 {
        self.right - self.left
    }
    fn height(self) -> u32 {
        self.bottom - self.top
    }
    fn is_bar(self) -> bool {
        self.height() <= 7 && self.width() >= self.height() * 12
    }
    fn extend(&mut self, other: Self) {
        self.left = self.left.min(other.left);
        self.right = self.right.max(other.right);
        self.top = self.top.min(other.top);
        self.bottom = self.bottom.max(other.bottom);
    }
    fn rect(self) -> Rect {
        Rect::new(self.left, self.top, self.width(), self.height())
    }
    // A component is made from interior pixel corners. One sample of
    // antialiasing outside the contour is always available on every side.
    fn with_margin(self) -> Rect {
        Rect::new(
            self.left - 1,
            self.top - 1,
            self.width() + 2,
            self.height() + 2,
        )
    }
}
#[derive(Clone, Copy, Debug)]
struct Span {
    b: Bounds,
    // Counts of edge pixels and their contiguous horizontal runs.
    // Wide, sparse outlines (e.g. control borders) have far fewer runs
    // per column than a row of character strokes.
    ink: u32,
    runs: u32,
    count: u32,
    // Preserve a dense word when it joins a thinner operator or label.
    has_word: bool,
    // Keep an aligned column boundary when the first glyph joins the rest of its label.
    column: bool,
}

impl Span {
    fn from_component(p: edges::Component, frame: impl Surface) -> Option<Self> {
        let w = p.bounds.width();
        let h = p.bounds.height();
        // Remove sparse outlines before grouping. Keeping one until the
        // final filter would hide any text inside it as a nested contour.
        if h > MAX_HEIGHT
            || p.ink < 4
            || p.ink * 10 < 18 * (w + h)
            || (w > h && p.ink * 4 < w * h && p.runs < 3 * h)
            || (w > h
                && p.ink * 5 < w * h
                && (p.runs < 4 * h || p.runs * 10 < w * 21)
                && !(h >= 18
                    && p.runs >= 4 * h
                    && p.runs * 2 >= 3 * w
                    && p.ink >= 5 * w
                    && p.ink * 8 >= w * h
                    && graphics::stems(frame, p.bounds)
                    && graphics::crosses_twice(frame, p.bounds)))
            || (p.ink * 6 < w * h && h > 50 && (p.runs < 4 * h || p.runs * 2 <= w * 5))
            || (h > 7 && w > h * 3 && p.ink < 5 * w && p.ink * 3 < w * h)
        {
            return None;
        }
        Some(Self {
            b: p.bounds,
            ink: p.ink,
            runs: p.runs,
            count: 1,
            has_word: w > h * 3 && p.ink * 4 >= w * h,
            column: false,
        })
    }
    fn add(&mut self, other: Self) {
        self.b.extend(other.b);
        self.ink += other.ink;
        self.runs += other.runs;
        self.count += other.count;
        self.has_word |= other.has_word;
    }
    fn strong(self) -> bool {
        let w = self.b.width();
        let h = self.b.height();
        (6..=MAX_HEIGHT).contains(&h)
            && w * 10 >= 12 * h
            && (self.count >= 2
                || (w * 10 >= 13 * h
                    && (self.ink * 100 > 42 * w * h || self.runs > 4 * h || self.ink > 13 * w)))
    }

    fn connected(self) -> bool {
        self.has_word
            && self.count == 1
            && (5..=36).contains(&self.b.height())
            && self.b.width() <= 6 * self.b.height()
            && self.runs * 2 >= self.b.width()
            && self.ink >= self.b.width() * 4
    }

    fn label(self, frame: impl Surface) -> bool {
        let (w, h) = (self.b.width(), self.b.height());
        if self.count == 1
            && (9..=56).contains(&h)
            && w * 10 >= 14 * h
            && w * 2 <= 7 * h
            && self.ink * 4 >= w * h
            && self.ink >= 5 * w
            && self.runs * 4 >= 3 * w
            && self.runs * 2 >= 3 * h
            && has_detail(frame, self.b)
            && connected_word(frame, self.b)
        {
            return true;
        }
        self.strong()
            && (h < 18 || w * 4 >= h * 5)
            && ((h >= 10 && self.ink * 8 >= w * h) || has_detail(frame, self.b))
            && self.ink >= w * 4
            && (self.count > 1 || w * 5 > 9 * h || (h <= 17 && self.ink * 2 >= w * h))
            && (self.has_word
                || self.runs * 10 >= w * 21
                || self.ink * 4 >= w * h
                || (self.count >= 3
                    && self.runs * 10 >= 9 * w
                    && self.ink * 5 >= w * h
                    && self.ink >= 5 * w)
                || (self.count >= 6 && self.runs * 2 >= 3 * w && self.ink * 7 >= w * h))
            || self.sparse_word(frame)
    }

    // Cursive strokes and stacked marks can span a taller, sparser
    // rectangle than Latin text. Look for independent stems on several
    // scanlines before admitting such a word. Avoid flat filled controls
    // and leave irregular image backgrounds to the overlay detector.
    fn sparse_word(self, frame: impl Surface) -> bool {
        let b = self.b;
        let (w, h) = (b.width(), b.height());
        if !(10..=60).contains(&h) || w > 1024 || self.ink * 8 < w * h || self.runs < 3 * h {
            return false;
        }
        let cursive = self.count == 1
            && w * 2 >= 3 * h
            && w <= 4 * h
            && self.ink >= 5 * w
            && self.runs * 4 >= 5 * w;
        let phrase =
            self.count >= 3 && w >= 3 * h && self.ink * 2 >= 7 * w && self.runs * 4 >= 3 * w;
        if !cursive && !phrase {
            return false;
        }
        graphics::stems(frame, b) && (self.count != 1 || graphics::crosses_twice(frame, b))
    }

    fn compatible(self, next: Self, words: bool) -> bool {
        let a = self.b;
        let b = next.b;
        let h = a.height().max(b.height());
        let small = a.height().min(b.height());
        let overlap = a.bottom.min(b.bottom).saturating_sub(a.top.max(b.top));
        if h < 5 || a.bottom.max(b.bottom) - a.top.min(b.top) > MAX_HEIGHT {
            return false;
        }
        let gap = b.left.saturating_sub(a.right);
        // A counter can sit just before the title of the next
        // column. Leave a full line-height gap to the larger heading.
        if self.count == 1
            && cells::compact(self)
            && a.height() < b.height()
            && gap >= h
            && b.width() >= 2 * h
        {
            return false;
        }
        // An avatar can occupy the height of two text lines and touch
        // the first few letters of each. Keep it out even if one of
        // those fragments would otherwise resemble a punctuation mark.
        if !self.has_word
            && (self.count == 1 || self.ink * 2 <= a.width() * h)
            && h >= 24
            && (a.width() * 4 >= 3 * h
                || (a.width() * 5 >= 2 * h && gap * 3 >= h && a.bottom > b.bottom + h / 4))
            && (a.width() * 4 <= 5 * h || (b.height() * 3 <= h && !horizontal_mark(next)))
            && a.height() == h
            && b.height() * 3 < 2 * h
            && gap * 6 >= h
            && (gap * 3 >= h || b.height() * 2 <= h || a.bottom > b.bottom + h / 4)
        {
            return false;
        }
        // A trailing comma can straddle the baseline with most of its
        // height below the preceding digits. Keep the mark in the crop
        // and let the recognizer decide whether it is punctuation.
        if next.count == 1
            && (a.width() >= h || (gap * 4 <= h && a.width() * 10 >= 9 * h))
            && b.height() * 5 <= 3 * h
            && b.width() * 2 <= h
            && b.top >= a.top + h / 2
            && b.bottom <= a.bottom + h.div_ceil(3)
            && b.left >= a.right
            && gap * 2 <= h
            && overlap * 3 >= small
        {
            return true;
        }
        if overlap * 2 < small {
            return false;
        }
        // An isolated shape at the start of a phrase can be a file icon,
        // radio, or divider. Compare its size to the adjacent text before
        // committing to a word join. Real glyphs within a word are tighter.
        let divider = gap * 3 <= h * 2
            && (a.width() * 6 <= a.height()
                || (a.width() * 4 <= a.height() && a.bottom > b.bottom + 1));
        // A single capital can look square too. A typical one precedes
        // a lowercase word with a smaller x-height, and stops at the
        // baseline even if the following word has descenders. A tightly
        // packed digit pair can likewise share a baseline and cap height
        // with its unit, especially at 1x where both digits touch.
        let initial = (gap <= h
            && a.width() * 10 <= 8 * h
            && a.top + h / 8 < b.top
            && a.bottom.abs_diff(b.bottom) <= 1
            && b.width() <= 2 * h)
            || (gap * 3 <= 2 * h
                && (a.width() * 10 <= h * 8 || (a.width() < h && b.width() >= h))
                && a.top.abs_diff(b.top) <= 1
                && a.bottom.abs_diff(b.bottom) <= 1)
            || gap * 2 <= h + 1
                && ((a.width() <= a.height() && a.top + h / 8 < b.top && a.bottom <= b.bottom + 1)
                    || (a.top == b.top
                        && a.bottom == b.bottom
                        && a.width() >= h
                        && self.ink * 5 >= 4 * a.width() * h));
        let pictogram = !initial
            && a.width() * 3 >= a.height() * 2
            && a.width() * 4 <= a.height() * 5
            && (b.height() * 3 >= h * 2 || b.width() > h * 2 || a.width() * 10 >= h * 9);
        if gap * 3 >= h && self.count == 1 && a.height() >= b.height() && (divider || pictogram) {
            return false;
        }
        // A connected script may end with a shorter, broad character
        // group. Keep it when its horizontal gap is narrow enough for
        // an ordinary within-word join.
        if gap * 6 <= h
            && small * 5 >= 2 * h
            && overlap * 5 >= 2 * h
            && a.width() >= h
            && b.width() * 3 <= h * 5
            && b.width() * 2 >= h
        {
            return true;
        }
        if small * 2 >= h && overlap * 20 >= h * 9 && gap * 4 <= h + 1 {
            return true;
        }
        // Adjacent right- and left-aligned columns can sit one
        // text height apart even when their labels are long.
        if next.column
            && gap * 5 >= small * 4
            && (a.width() >= a.height() * 3 || (gap >= h && b.width() >= 3 * b.height()))
            && b.width() >= b.height() * 2
            && self.strong()
            && next.strong()
        {
            return false;
        }
        // Sparsely outlined controls can leave opposing thin arcs.
        // Joining across these gaps can swallow the following title.
        if !words || gap * 4 > h * 5 || (gap * 3 > 2 * h && a.width() * 3 < h && b.width() * 3 < h)
        {
            return false;
        }
        if small * 2 < h {
            // A short cursive word may have no ascenders. Its many
            // strokes and broad footprint rule out a detached accent.
            let (short, long) = if a.height() < b.height() {
                (self, next)
            } else {
                (next, self)
            };
            if gap * 2 <= h
                && overlap * 4 >= small * 3
                && (7..=16).contains(&small)
                && short.b.bottom + h / 4 >= long.b.bottom
                && short.b.bottom <= long.b.bottom + 2
                && small * 3 >= h
                && short.count == 1
                && short.b.width() >= 2 * small
                && short.b.width() <= 4 * small
                && short.ink >= 4 * short.b.width()
                && short.runs * 3 >= 2 * short.b.width()
                && short.ink * 4 >= short.b.width() * small
                && long.strong()
                && long.b.width() >= 2 * h
            {
                return true;
            }
            let (mark, body) = if a.height() < b.height() {
                (a, next)
            } else {
                (b, self)
            };
            let is_op =
                mark.height() < 8 && mark.width() >= 2 * mark.height() && mark.width() <= 2 * h;
            if (!is_op && mark.width() * 3 > h * 2) || body.b.width() * 2 < h {
                return false;
            }
            if gap * 2 > h
                && (!body.strong() || body.b.width() < 2 * h || (!is_op && mark.height() * 4 < h))
            {
                return false;
            }
            return overlap * 5 >= small * 4 && gap * 10 <= h * 11;
        }
        if overlap * 20 < h * 9 {
            return false;
        }
        let icon = |s: Span| {
            let b = s.b;
            s.count == 1
                && b.width() * 10 > h * 8
                && b.width() <= b.height() * 2
                && (b.width() * 5 <= b.height() * 9 || s.runs < 2 * b.height())
                && b.height() * 10 >= h * 6
                && !(s.ink * 2 >= b.width() * b.height() && b.height() <= 17)
        };
        if (icon(self) || icon(next)) && gap * 2 > h {
            let (short, long) = if icon(next) {
                (next, self)
            } else {
                (self, next)
            };
            let b = short.b;
            if !(b.width() * 2 >= 3 * b.height()
                && b.width() <= 2 * b.height()
                && (8..=18).contains(&b.height())
                && short.ink * 5 >= b.width() * b.height() * 2
                && short.runs >= b.width()
                && long.b.width() >= 3 * h
                && long.strong()
                && b.bottom.abs_diff(long.b.bottom) <= 2
                && b.top.abs_diff(long.b.top) <= 2)
            {
                return false;
            }
        }
        true
    }
}

// Sweep from left to right. At each position, only retain groups still
// close enough to accept another character. Vertical bands keep the cost
// local even for hundreds of densely packed editor rows. A join requires
// vertical overlap, so the two groups necessarily share at least one band.
fn group(
    parts: &mut Vec<Span>,
    words: bool,
    frame: impl Surface,
    budget: &mut usize,
) -> Result<(), String> {
    const BAND: usize = 24;
    let bands = |b: Bounds| b.top as usize / BAND..(b.bottom as usize).div_ceil(BAND);
    parts.sort_unstable_by_key(|s| (s.b.left, std::cmp::Reverse(s.b.right), s.b.top));
    let mut active = vec![Vec::<usize>::new(); (frame.height() as usize).div_ceil(BAND)];
    let mut len = 0;
    for i in 0..parts.len() {
        let next = parts[i];
        let b = next.b;
        let mut matched = None;
        let mut contained = false;
        for band in &mut active[bands(b)] {
            charge(budget, band.len())?;
            band.retain(|&j| {
                let prev = parts[j];
                let a = prev.b;
                if a.right + a.height() * 2 < b.left {
                    return false;
                }
                // A closed loop inside an existing contour, e.g. the
                // counter of an O, cannot seed an independent label.
                if b.right <= a.right && a.top <= b.top && b.bottom <= a.bottom {
                    contained = true;
                } else if prev.compatible(next, words) && !separate_control(frame, prev, next) {
                    matched = Some(matched.map_or(j, |k: usize| k.max(j)));
                }
                true
            });
        }
        if contained {
            continue;
        }
        if let Some(j) = matched {
            let old = bands(parts[j].b);
            parts[j].add(next);
            let new = bands(parts[j].b);
            for band in &mut active[new.start..old.start] {
                band.push(j);
            }
            for band in &mut active[old.end..new.end] {
                band.push(j);
            }
        } else {
            parts[len] = next;
            for band in &mut active[bands(b)] {
                band.push(len);
            }
            len += 1;
        }
    }
    parts.truncate(len);
    Ok(())
}

fn pixel(frame: impl Surface, x: u32, y: u32) -> [u8; 4] {
    frame.pixel(x, y)
}
fn distance(a: [u8; 4], b: [u8; 4]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
        .min(a[3].max(b[3]))
        .max(a[3].abs_diff(b[3]))
}

// A solid terminal caret can share an edge with the last glyph. Detect
// columns that are uniformly filled all the way from top to bottom,
// then recompute ink bounds on the remaining text.
fn without_cursor(frame: impl Surface, b: Bounds) -> Rect {
    let h = b.height();
    if h < 8 || b.width() < h {
        return b.rect();
    }
    let mut cut = b.right;
    while cut > b.left && b.right - cut <= h {
        let x = cut - 1;
        let fg = pixel(frame, x, b.top);
        let bg = pixel(frame, x, b.top - 1);
        if distance(fg, bg) < 24 || distance(fg, pixel(frame, x, b.bottom)) < 24 {
            break;
        }
        if (b.top + 1..b.bottom).any(|y| distance(fg, pixel(frame, x, y)) > 12) {
            break;
        }
        cut = x;
    }
    let width = b.right - cut;
    if width * 3 < h || width * 4 > 3 * h {
        return b.rect();
    }
    let mut ink = Bounds {
        left: cut,
        right: b.left,
        top: b.bottom,
        bottom: b.top,
    };
    for x in b.left..cut {
        let bg = pixel(frame, x, b.top - 1);
        for y in b.top..b.bottom {
            if distance(bg, pixel(frame, x, y)) >= 26 {
                ink.left = ink.left.min(x);
                ink.top = ink.top.min(y);
                ink.right = ink.right.max(x + 1);
                ink.bottom = ink.bottom.max(y + 1);
            }
        }
    }
    if ink.left >= ink.right || ink.top >= ink.bottom {
        b.rect()
    } else {
        ink.rect()
    }
}

pub fn detect(frame: impl Surface) -> Result<Vec<Rect>, String> {
    if frame.width() < 2 || frame.height() < 2 {
        return Ok(Vec::new());
    }
    from_components(frame, edges::components(frame)?)
}

// Isolated glyphs in short fields have local edges. At 64 pixels
// contrast can depend on neighboring tiles. Keep those, small bars,
// or ambiguous left-to-right ordering on the normal detection path.
#[derive(Default)]
pub(crate) struct DigitParts(Vec<edges::Component>);

impl DigitParts {
    pub fn isolated(frame: Frame<'_>) -> Option<Self> {
        if frame.height >= 64 {
            return None;
        }
        let mut parts = edges::components(frame).ok()?;
        if parts.is_empty() || parts.len() > 4 {
            return None;
        }
        // The first grouping step sorts on the left edges of non-bars.
        parts.sort_unstable_by_key(|p| p.bounds.left);
        if parts
            .windows(2)
            .any(|p| p[0].bounds.left == p[1].bounds.left)
            || parts.iter().any(|p| p.bounds.is_bar())
        {
            return None;
        }
        // Merges may have left a large allocation behind.
        parts.shrink_to_fit();
        Some(Self(parts))
    }

    pub fn append(&mut self, glyph: &Self, x: u32) -> bool {
        // The detector joins diagonal corners, so require a blank
        // column between the previous and current edge components.
        let Some(first) = glyph.0.first() else {
            return false;
        };
        let left = first.bounds.left + x;
        if self.0.iter().any(|p| p.bounds.right + 1 >= left) {
            return false;
        }
        self.0.extend(glyph.0.iter().map(|&p| {
            let mut part = p;
            part.bounds.left += x;
            part.bounds.right += x;
            part
        }));
        true
    }

    pub fn detect(self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        from_components(frame, self.0)
    }
}

fn from_components(
    frame: impl Surface,
    components: Vec<edges::Component>,
) -> Result<Vec<Rect>, String> {
    let mut budget = 1 << 24;
    let mut parts = Vec::new();
    let mut bars = Vec::new();
    for span in components
        .into_iter()
        .filter_map(|p| Span::from_component(p, frame))
    {
        let b = span.b;
        if graphics::graphic(frame, span) {
            continue;
        }
        if b.is_bar() {
            bars.push(b);
        } else {
            parts.push(span);
        }
    }
    // Build tight words before using their height to bridge whitespace.
    // A second pass admits a short leading glyph when its right neighbor
    // has since become a full word. Finally reunite any parts bridged by
    // a detached mark.
    marks::stacks(&mut parts, &mut budget)?;
    group(&mut parts, false, frame, &mut budget)?;
    graphics::remove_grids(frame, &mut parts);
    graphics::remove_plots(&mut parts, &mut budget)?;
    marks::assignments(frame, &mut parts, &mut budget)?;
    cells::column_starts(&mut parts, frame.width() as usize);
    let fields = fields::Fields::new(&parts);
    group(&mut parts, true, frame, &mut budget)?;
    group(&mut parts, true, frame, &mut budget)?;
    marks::attach(&mut parts, &mut budget)?;
    group(&mut parts, true, frame, &mut budget)?;
    // Both passes search for neighboring values within a row.
    parts.sort_unstable_by_key(|s| s.b.top);
    let mut lines = marks::signed_changes(frame, &mut parts, &mut budget)?;
    lines.extend(cells::isolated(frame, &parts, &mut budget)?);
    let mut keys = Vec::new();
    for s in parts {
        let h = s.b.height();
        if s.label(frame) {
            lines.push(if h < 10 {
                s.b.with_margin()
            } else {
                without_cursor(frame, s.b)
            });
        } else if let Some(key) = cells::boxed(frame, s) {
            keys.push(key);
        }
    }
    cells::add_shortcuts(&mut keys, &mut lines);
    // Inline terminal diff marks may form one long horizontal contour.
    // Defer them until we can distinguish an adjacent label from a rule.
    for bar in bars {
        charge(&mut budget, lines.len())?;
        for line in &mut lines {
            if bar.left < line.right()
                || bar.left - line.right() > line.height
                || bar.width() > line.height * 20
                || bar.height() * 3 > line.height
            {
                continue;
            }
            if (bar.top + bar.bottom).abs_diff(2 * line.y + line.height) * 2 <= line.height {
                line.width = bar.right - line.x;
                break;
            }
        }
    }
    graphics::refine(frame, &mut lines, &mut budget)?;
    fields.split(frame, &mut lines);
    crate::incremental::sort_reading_order(&mut lines, |r| *r);
    // A compact keycap can also qualify as a gutter digit.
    lines.dedup();
    paragraphs::repair(frame, &mut lines);
    Ok(lines)
}
