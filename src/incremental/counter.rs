//! Recognize one changing numeric field from this stream's own high-confidence
//! observations. A glyph must match in every RGBA byte. No sequence prediction.

use super::damage::Plan;
use crate::{Frame, Line, Rect, Word, layout::DigitParts};

type Pixel = [u8; 4];
const MIN_CONFIDENCE: f32 = 0.97;
const MAX_DIGITS: usize = 16;
const MAX_AREA: u64 = 8192;
const MAX_BYTES: usize = 256 * 1024;

#[derive(Default)]
pub(super) struct Counter {
    band: Rect,
    background: Pixel,
    count: usize,
    // At small sizes, adjacent antialiasing can leave no clear gap at
    // all. In that case bind each template to a fixed cell and position.
    fixed: Vec<Rect>,
    examples: Vec<Example>,
    bytes: usize,
}

struct Example {
    position: Option<usize>,
    symbol: u8,
    pixels: Box<[u8]>,
    digit: Option<DigitParts>,
    weakest: f32,
}

fn rows(frame: Frame<'_>, r: Rect) -> impl Iterator<Item = &[u8]> {
    (r.y..r.bottom()).map(move |y| {
        let start = y as usize * frame.stride + r.x as usize * 4;
        &frame.pixels[start..start + r.width as usize * 4]
    })
}

// Estimate tabular digit advances from all observed centers. A narrow
// glyph can move the midpoint of a gap by one pixel, causing a neighbor's
// antialiasing to spill into the wrong cell on subsequent frames.
fn digit_grid(cells: &[Rect]) -> Option<(f32, f32)> {
    if cells.len() < 3 {
        return None;
    }
    let n = cells.len() as f32;
    let center = |r: &Rect| r.x as f32 + 0.5 * r.width as f32;
    let mean = cells.iter().map(center).sum::<f32>() / n;
    let mut xx = 0.0;
    let mut xy = 0.0;
    for (i, r) in cells.iter().enumerate() {
        let delta = i as f32 + 0.5 - n / 2.0;
        xx += delta * delta;
        xy += delta * (center(r) - mean);
    }
    let pitch = xy / xx;
    let origin = mean - n * pitch / 2.0;
    cells
        .iter()
        .enumerate()
        .all(|(i, r)| {
            let expected = origin + (i as f32 + 0.5) * pitch;
            (center(r) - expected).abs() <= 1.0 && r.width >= 3
        })
        .then_some((origin, pitch))
}

// A single ASCII field with an optional alphabetic label. Do not slice
// a multi-script token or another number out of contextual predictions.
fn field(line: &Line) -> Option<&Word> {
    let (word, labels) = line.words.split_last()?;
    let text = &word.text;
    let prefix = line.text.strip_suffix(text)?;
    if labels.is_empty() {
        if !prefix.is_empty() {
            return None;
        }
    } else if !prefix.ends_with(' ')
        || !prefix.bytes().all(|c| c == b' ' || c.is_ascii_alphabetic())
        || !prefix
            .split_ascii_whitespace()
            .eq(labels.iter().map(|w| w.text.as_str()))
    {
        return None;
    }
    ((1..=MAX_DIGITS).contains(&text.len())
        && text.starts_with(|c: char| c.is_ascii_digit())
        && text.ends_with(|c: char| c.is_ascii_digit())
        && text
            .bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b':' | b',' | b'.'))
        && !text
            .as_bytes()
            .windows(2)
            .any(|p| !p[0].is_ascii_digit() && !p[1].is_ascii_digit())
        && word.rect.intersection(line.rect) == Some(word.rect)
        && word.rect.right() == line.rect.right()
        && word.rect.height == line.rect.height
        && (6..=72).contains(&word.rect.height))
    .then_some(word)
}

fn confident(line: &Line, word: &Word) -> bool {
    line.weakest >= MIN_CONFIDENCE && word.confidence >= MIN_CONFIDENCE
}

impl Counter {
    fn source<'a>(&self, plan: &Plan, old: &'a [Line]) -> Option<(&'a Line, &'a Word)> {
        if self.count == 0
            || plan.ignored_pixels != 0
            || self.band.intersection(plan.damage) != Some(plan.damage)
            || plan.regions.len() != 1
        {
            return None;
        }
        let mut touched = old
            .iter()
            .zip(&plan.replace)
            .filter(|(_, replace)| **replace);
        let (original, _) = touched.next()?;
        let word = field(original)?;
        (touched.next().is_none() && self.matches(word)).then_some((original, word))
    }

    pub fn remember(&mut self, frame: Frame<'_>, plan: &Plan, old: &[Line], fresh: &[Line]) {
        if let [line] = fresh
            && let Some(word) = field(line)
        {
            // Moving to the same-sized field on a different screen is not
            // continuity. Keep examples only across edits inside this band.
            let continuing = self.matches(word)
                && self.source(plan, old).is_some_and(|(prev, value)| {
                    line.text.strip_suffix(&word.text) == prev.text.strip_suffix(&value.text)
                        && word
                            .text
                            .bytes()
                            .zip(value.text.bytes())
                            .all(|(a, b)| a == b || a.is_ascii_digit() && b.is_ascii_digit())
                });
            if continuing && (!confident(line, word) || self.learn(frame, word, line.weakest)) {
                return;
            }
            if confident(line, word)
                && let Some(mut next) = Self::segment(frame, line, word)
                && next.learn(frame, word, line.weakest)
            {
                *self = next;
                return;
            }
        }
        *self = Self::default();
    }

    fn matches(&self, word: &Word) -> bool {
        self.count != 0
            && self.count == word.text.len()
            && (self.band.y + 2).abs_diff(word.rect.y) <= 1
            && (self.band.bottom() - 2).abs_diff(word.rect.bottom()) <= 1
            && self.band.intersection(word.rect) == Some(word.rect)
    }

    fn lookup(&self, frame: Frame<'_>, r: Rect, position: Option<usize>) -> Option<&Example> {
        self.examples.iter().find(|e| {
            e.position == position
                && e.pixels.len() == r.area() as usize * 4
                && rows(frame, r)
                    .zip(e.pixels.chunks_exact(r.width as usize * 4))
                    .all(|(a, b)| a == b)
        })
    }

    fn learn(&mut self, frame: Frame<'_>, word: &Word, weakest: f32) -> bool {
        let Some(cells) = self.cells(frame) else {
            // An occasional touching pair should not evict already
            // confirmed isolated glyphs. Do not learn from the pair.
            return !self.examples.is_empty();
        };
        // The layout can shift under a fixed-width field. Never register
        // a blank cell, a clipped line or a neighboring stroke as a digit.
        let Some(peaks) = self.projection(frame) else {
            return false;
        };
        if cells.iter().any(|r| {
            let start = (r.x - self.band.x) as usize;
            !peaks[start..start + r.width as usize]
                .iter()
                .any(|&v| v >= 24)
        }) {
            return false;
        }
        for (i, (r, symbol)) in cells.into_iter().zip(word.text.bytes()).enumerate() {
            let position = (!self.fixed.is_empty()).then_some(i);
            if let Some(existing) = self.lookup(frame, r, position) {
                if existing.symbol != symbol {
                    return false;
                }
                continue;
            }
            let len = r.area() as usize * 4;
            if self.bytes + len > MAX_BYTES || self.examples.len() >= 128 {
                return false;
            }
            let mut pixels = Vec::with_capacity(len);
            for row in rows(frame, r) {
                pixels.extend_from_slice(row);
            }
            self.bytes += len;
            let digit = if position.is_none() && r.x > self.band.x && r.right() < self.band.right()
            {
                let padded = Rect::new(r.x - 1, r.y, r.width + 2, r.height);
                frame.crop(padded).and_then(DigitParts::isolated)
            } else {
                None
            };
            self.examples.push(Example {
                digit,
                position,
                symbol,
                pixels: pixels.into_boxed_slice(),
                weakest,
            });
        }
        true
    }

    fn segment(frame: Frame<'_>, line: &Line, word: &Word) -> Option<Self> {
        let r = word.rect;
        let margin = r.height.div_ceil(2);
        let mut left = r.x.saturating_sub(margin);
        if line.words.len() > 1 {
            let prev = line.words[line.words.len() - 2].rect;
            if prev.right() >= r.x {
                return None;
            }
            left = left.max(prev.right().midpoint(r.x));
        }
        let right = (r.right() + margin).min(frame.width);
        let band = Rect::new(left, r.y.checked_sub(2)?, right - left, r.height + 4);
        if band.bottom() > frame.height || band.area() > MAX_AREA {
            return None;
        }
        let background = *rows(frame, band).next()?.first_chunk::<4>()?;
        let mut field = Self {
            band,
            background,
            count: word.text.len(),
            ..Self::default()
        };
        let peaks = field.projection(frame)?;
        let peak = *peaks.iter().max()?;
        if peak < 24 {
            return None;
        }
        if word.text.bytes().all(|c| c.is_ascii_digit()) && field.runs(&peaks, 1).is_some() {
            return Some(field);
        }
        // Only the first confident read proposes boundaries. A low-contrast
        // valley may separate cells, but all edge pixels and margins are
        // retained for byte-exact comparison, even the faintest antialiasing.
        for floor in [1, peak / 8, peak / 4, peak / 3] {
            if let Some(mut cells) = field.runs(&peaks, floor) {
                let grid = if word.text.bytes().all(|c| c.is_ascii_digit()) {
                    digit_grid(&cells)
                } else {
                    None
                };
                let mut start = left;
                for i in 0..cells.len() {
                    let end = if let Some(next) = cells.get(i + 1) {
                        let middle = cells[i].right().midpoint(next.x);
                        grid.map(|(origin, pitch)| (origin + pitch * (i + 1) as f32).round() as u32)
                            .filter(|&x| x.abs_diff(middle) <= 1 && x > start && x < right)
                            .unwrap_or(middle)
                    } else {
                        right
                    };
                    cells[i].x = start;
                    cells[i].width = end - start;
                    start = end;
                }
                field.fixed = cells;
                return Some(field);
            }
        }
        None
    }

    fn projection(&self, frame: Frame<'_>) -> Option<Vec<u8>> {
        let mut peaks = vec![0u8; self.band.width as usize];
        for (i, row) in rows(frame, self.band).enumerate() {
            for (p, peak) in row.as_chunks::<4>().0.iter().zip(&mut peaks) {
                if (i == 0 || i + 1 == self.band.height as usize) && p != &self.background {
                    return None;
                }
                let intensity = (0..4).map(|k| p[k].abs_diff(self.background[k])).max()?;
                *peak = (*peak).max(intensity);
            }
        }
        (peaks.first() == Some(&0) && peaks.last() == Some(&0)).then_some(peaks)
    }

    fn runs(&self, peaks: &[u8], floor: u8) -> Option<Vec<Rect>> {
        let mut out: Vec<Rect> = Vec::with_capacity(self.count);
        let mut x = 0;
        while x < peaks.len() {
            if peaks[x] < floor {
                x += 1;
                continue;
            }
            let start = x;
            while x < peaks.len() && peaks[x] >= floor {
                x += 1;
            }
            let left = self.band.x + start as u32;
            if out.len() == self.count
                || out
                    .last()
                    .is_some_and(|p| left - p.right() > self.band.height / 2)
            {
                return None;
            }
            out.push(Rect::new(
                left,
                self.band.y,
                (x - start) as u32,
                self.band.height,
            ));
        }
        (out.len() == self.count).then_some(out)
    }

    fn cells(&self, frame: Frame<'_>) -> Option<Vec<Rect>> {
        if self.fixed.is_empty() {
            // The full height of every ink column is compared. Every other
            // column must still have the field's exact background color.
            let mut active = vec![0u8; self.band.width as usize];
            for row in rows(frame, self.band) {
                for (p, occupied) in row.as_chunks::<4>().0.iter().zip(&mut active) {
                    *occupied |= u8::from(*p != self.background);
                }
            }
            self.runs(&active, 1)
        } else {
            Some(self.fixed.clone())
        }
    }

    pub fn recognize(&self, frame: Frame<'_>, plan: &Plan, old: &[Line]) -> Option<Line> {
        let (original, word) = self.source(plan, old)?;
        if !confident(original, word) {
            return None;
        }
        let region = plan.regions[0];
        let mut text = String::with_capacity(self.count);
        let mut weakest = original.weakest;
        let cells = self.cells(frame)?;
        // Do not keep a previous word split across a shifted label.
        if original.words.len() > 1 && self.fixed.is_empty() && cells[0].x.abs_diff(word.rect.x) > 2
        {
            return None;
        }
        // For separated digits every intervening column must match
        // the background, and each cell must match byte for byte.
        let mut contours = (original.words.len() == 1
            && self.fixed.is_empty()
            && cells[0].x > self.band.x
            && cells.last()?.right() < self.band.right())
        .then(DigitParts::default);
        for (i, r) in cells.into_iter().enumerate() {
            let sample = self.lookup(frame, r, (!self.fixed.is_empty()).then_some(i))?;
            if let Some(known) = &mut contours
                && !sample
                    .digit
                    .as_ref()
                    .is_some_and(|d| known.append(d, r.x - 1 - self.band.x))
            {
                contours = None;
            }
            let prev = word.text.as_bytes()[i];
            if prev != sample.symbol && (!prev.is_ascii_digit() || !sample.symbol.is_ascii_digit())
            {
                return None;
            }
            text.push(char::from(sample.symbol));
            weakest = weakest.min(sample.weakest);
        }
        if text == word.text {
            return None;
        }

        // Preserve the reader's geometry even when only round digits
        // extend above or below the cap height. A split or join requires
        // contextual recognition of the complete region.
        let x = original.rect.x.saturating_sub(3).min(self.band.x);
        let crop = Rect::new(x, self.band.y, self.band.right() - x, self.band.height);
        let crop = crop.intersection(region)?;
        let view = frame.crop(crop)?;
        let detected = match contours {
            Some(parts) if crop == self.band => parts.detect(view),
            _ => crate::detect(view),
        }
        .ok()?;
        let [rect] = detected.as_slice() else {
            return None;
        };
        let rect = rect.translated(crop.x, crop.y);
        let mut line = original.clone();
        line.text.truncate(line.text.len() - word.text.len());
        line.text.push_str(&text);
        if line.words.len() == 1 {
            line.words[0].rect = rect;
        } else if rect.x == line.rect.x && rect.right() > word.rect.x {
            for part in &mut line.words {
                part.rect.y = rect.y;
                part.rect.height = rect.height;
            }
            line.words.last_mut()?.rect.width = rect.right() - word.rect.x;
        } else {
            return None;
        }
        line.rect = rect;
        line.weakest = weakest;
        line.confidence = weakest;
        let last = line.words.last_mut()?;
        last.text = text;
        last.confidence = weakest;
        Some(line)
    }
}
