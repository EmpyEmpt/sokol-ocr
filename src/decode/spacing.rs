//! Recover an uncertain space from CTC evidence and project the word boundaries
//! to original image coordinates using the visible gaps in the prepared line.
use super::{ALPHABET, Prepared, SPACE, STRIDE, Token, Word, partition};
use std::ops::Range;

pub(super) fn resolve(tokens: &mut Vec<Token>, logits: &[f32], prep: &Prepared) {
    // Work backwards so inserting a separator never shifts an unvisited pair.
    let mut cutoff = None;
    for i in (1..tokens.len()).rev() {
        let (a, b) = (&tokens[i - 1], &tokens[i]);
        if a.class == SPACE || b.class == SPACE {
            continue;
        }
        let Some(space) = space_between(logits, a.end, b.start) else {
            continue;
        };
        if space.probability <= 0.5 {
            // Keep the model's uncertainty in the returned score, even when
            // spacing in the image provides independent evidence for a word.
            let min = cutoff.get_or_insert_with(|| space_width(tokens, prep));
            if gap(a, b, space.center(), prep).len() < *min {
                continue;
            }
        }
        tokens.insert(i, space);
    }
}

/// A space can be more likely than a join even if blank wins every frame.
/// Compare one contiguous space run with no space in this interval. In the
/// binary projection (space or other), each path's odds are the product of
/// the per-frame odds over the run. Sum all possible runs in one pass.
fn space_between(logits: &[f32], start: usize, end: usize) -> Option<Token> {
    if end == start {
        return None;
    }
    let (mut ending, mut total) = (0.0, 0.0);
    let (mut peak, mut best) = (start, 0.0);
    for time in start..end {
        let row = &logits[time * ALPHABET.len()..(time + 1) * ALPHABET.len()];
        let margin = row[SPACE] - row[0];
        if margin < -10.0 {
            ending = 0.0;
            continue;
        }
        let weight = margin.exp();
        let odds = weight / (partition(row, row[0]) - weight);
        ending = (1.0 + ending) * odds;
        total += ending;
        if odds > best {
            peak = time;
            best = odds;
        }
    }
    // Ignore evidence weaker than one class under a uniform distribution.
    let probability = total / (1.0 + total);
    (probability > 1.0 / ALPHABET.len() as f32).then_some(Token {
        class: SPACE,
        start: peak,
        end: peak + 1,
        peak,
        probability,
    })
}

/// Only use spacing evidence on lines with a recognized space to compare
/// against. Wide tracking, monospace text and resampling all affect the gaps.
fn space_width(tokens: &[Token], prep: &Prepared) -> usize {
    let mut letters = Vec::new();
    let mut spaces = Vec::new();
    let mut previous: Option<usize> = None;
    for (i, b) in tokens.iter().enumerate().filter(|(_, t)| t.class != SPACE) {
        if let Some(j) = previous {
            let a = &tokens[j];
            let width = gap(a, b, (a.center() + b.center()) / 2, prep).len();
            if i == j + 1 {
                letters.push(width);
            } else {
                spaces.push(width);
            }
        }
        previous = Some(i);
    }
    if spaces.is_empty() || letters.len() < 3 {
        return usize::MAX;
    }
    let median = |widths: &mut [usize]| *widths.select_nth_unstable(widths.len() / 2).1;
    let letter = median(&mut letters);
    let space = median(&mut spaces);
    // Require at least one full timestep of clear background and a gap
    // typical of the other word breaks, well above the letter spacing.
    STRIDE.max(2 * letter + 1).max((3 * space).div_ceil(4))
}

pub(super) fn bounds(tokens: &[Token], end: usize, next: usize, prep: &Prepared) -> (u32, u32) {
    let target = (tokens[end].center() + tokens[next - 1].center()) / 2;
    let span = gap(&tokens[end - 1], &tokens[next], target, prep);
    let ink_end = prep.left + prep.ink_width;
    let map = |x: usize| {
        let offset = x.clamp(prep.left, ink_end) - prep.left;
        prep.content.x
            + ((offset * prep.content.width as usize + prep.ink_width / 2) / prep.ink_width) as u32
    };
    (map(span.start), map(span.end))
}

/// Search between adjacent character peaks for the whitespace closest to
/// the target column. CTC spikes are narrower than the glyphs themselves.
fn gap(a: &Token, b: &Token, target: usize, prep: &Prepared) -> Range<usize> {
    let lo = a.center().max(prep.left);
    let hi = b.center().min(prep.left + prep.ink_width);
    let mut best = target..target;
    let mut distance = usize::MAX;
    let mut start = lo;
    for x in lo..hi {
        let ink = prep.data.chunks_exact(prep.width).any(|row| row[x] > -0.8);
        if ink {
            start = x + 1;
            continue;
        }
        let d = target.abs_diff(target.clamp(start, x));
        if d <= distance {
            best = start..x + 1;
            distance = d;
        }
    }
    best
}

// CTC often emits a single space for a wider blank run. In a row of numeric
// fields, restore repeated spaces only if all the word edges and gaps fit
// one character grid. A single measured space anchors the unit of advance.
pub(super) fn columns(tokens: &[Token], words: &[Word]) -> Option<String> {
    let count = words.len();
    if count < 3 || tokens.len() < count + 5 {
        return None;
    }
    let numeric = words.iter().filter(|w| {
        w.text.bytes().any(|b| b.is_ascii_digit()) && !w.text.chars().any(char::is_alphabetic)
    });
    if numeric.take(2).count() != 2
        || tokens.iter().filter(|t| t.class == SPACE).count() != count - 1
    {
        return None;
    }

    // Estimate pitch from ink widths first, then fit it again across the
    // whole line with the proposed spaces. Wide gutters may separate columns.
    let chars = tokens.len() - (count - 1);
    let pitch = words.iter().map(|w| w.rect.width as f32).sum::<f32>() / chars as f32;
    let gap = |p: &[Word]| p[1].rect.x.saturating_sub(p[0].rect.right()) as f32;
    let spaces = |p: &[Word]| (gap(p) / pitch).round() as usize;
    let (mut blanks, mut single, mut wide) = (0, false, false);
    for pair in words.windows(2) {
        let n = spaces(pair);
        match n {
            1 => single = true,
            2..=8 => wide = true,
            _ => return None,
        }
        blanks += n;
    }
    if !single || !wide {
        return None;
    }
    let left = words[0].rect.x;
    let width = words.last()?.rect.right().saturating_sub(left) as f32;
    let cell = width / (chars + blanks) as f32;
    let height = words[0].rect.height as f32;
    if cell < 5.0 || cell < 0.45 * height || cell > height {
        return None;
    }
    let aligned =
        |x: u32, at: usize| (x.saturating_sub(left) as f32 - at as f32 * cell).abs() <= 0.25 * cell;
    let mut at = 0;
    let mut text = String::new();
    for (i, word) in words.iter().enumerate() {
        if i > 0 {
            let pair = &words[i - 1..=i];
            let n = spaces(pair);
            if (gap(pair) - n as f32 * cell).abs() > 0.2 * cell {
                return None;
            }
            at += n;
            text.extend(std::iter::repeat_n(' ', n));
        }
        if !aligned(word.rect.x, at) {
            return None;
        }
        at += word.text.chars().count();
        if !aligned(word.rect.right(), at) {
            return None;
        }
        text.push_str(&word.text);
    }
    Some(text)
}
