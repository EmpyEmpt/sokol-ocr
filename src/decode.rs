//! CTC decoding and projection from line coordinates back into the frame.

#[cfg(target_os = "macos")]
mod cjk;
mod context;
mod glyph;
mod script;
mod spacing;

use crate::{ALPHABET, Line, Rect, Word, preprocess::Prepared};

const STRIDE: usize = 4;
const SPACE: usize = 1;

/// One contiguous run of a nonblank CTC class. The peak is used for confidence
/// and script evidence. The entire half-open run is used for word geometry.
struct Token {
    class: usize,
    start: usize,
    end: usize,
    peak: usize,
    probability: f32,
}

impl Token {
    fn ch(&self) -> char {
        ALPHABET[self.class]
    }

    fn center(&self) -> usize {
        (self.start + self.end - 1) * STRIDE / 2
    }

    fn margin(&self, logits: &[f32], other: usize) -> f32 {
        let offset = self.peak * ALPHABET.len();
        logits[offset + self.class] - logits[offset + other]
    }

    fn select(&mut self, logits: &[f32], other: usize) {
        // A contextual choice still carries the network's uncertainty.
        self.probability *= (-self.margin(logits, other)).exp();
        self.class = other;
    }

    fn alternative(&self, logits: &[f32], candidate: char, limit: f32) -> Option<usize> {
        let class = ALPHABET.iter().position(|&c| c == candidate)?;
        (self.margin(logits, class) <= limit).then_some(class)
    }
}

pub fn line(logits: &[f32], prep: &Prepared, literal: bool) -> Option<Line> {
    line_using(logits, prep, literal, ALPHABET)
}

#[inline]
fn line_using(logits: &[f32], prep: &Prepared, literal: bool, alphabet: &[char]) -> Option<Line> {
    let rect = prep.content;
    if prep.ink_width == 0 || rect.width == 0 || rect.height == 0 {
        return None;
    }

    // Drop extra right padding added for wider lines in the same batch.
    let frames = prep.width.div_ceil(STRIDE);
    let logits = logits.get(..frames * alphabet.len())?;
    let mut tokens = collapse(logits.chunks_exact(alphabet.len()).map(winner));
    if !literal {
        glyph::recover_zeros(&mut tokens, logits, prep);
        spacing::resolve(&mut tokens, logits, prep);
        script::resolve(&mut tokens, logits, prep);
        context::resolve(&mut tokens, logits, prep);
    }
    let mut line = render(&tokens, prep, literal, alphabet)?;
    if !literal && line.weakest >= 0.90 && line.confidence >= 0.99 {
        trim_unused_ink(&mut line, &tokens, prep);
    }
    Some(line)
}

// The detector sometimes groups graphic controls with a label. A long
// interval with no CTC emission and a visible blank band before the first
// or after the last glyph give two independent signals for a detached edge.
// Keep the line rectangle unchanged until any inline joins have finished.
fn trim_unused_ink(line: &mut Line, tokens: &[Token], prep: &Prepared) {
    if prep.ink_width < 60
        || prep.left + prep.ink_width > prep.width
        || prep.data.len() < 32 * prep.width
    {
        return;
    }
    let mut text = tokens.iter().filter(|t| t.class != SPACE);
    let Some(first) = text.next() else { return };
    let Some(last) = text.next_back() else { return };
    if text.next().is_none() {
        return;
    }
    let left = first.center().saturating_sub(prep.left);
    let right = (prep.left + prep.ink_width).saturating_sub(last.center() + 1);
    let projection = |margin: usize, flip: bool| -> u32 {
        if margin < 42 || margin >= prep.ink_width {
            return 0;
        }
        let mut gap = 0;
        let mut seen = false;
        for i in (margin.saturating_sub(40)..=(margin + 3).min(prep.ink_width - 1)).rev() {
            let x = prep.left + if flip { prep.ink_width - 1 - i } else { i };
            if prep.data.chunks_exact(prep.width).any(|row| row[x] > -0.5) {
                gap = 0;
                seen = true;
            } else if seen {
                gap += 1;
                if gap == 8 {
                    return ((i + gap) * prep.content.width as usize / prep.ink_width) as u32;
                }
            }
        }
        0
    };
    let dx = projection(left, false);
    if let Some(word) = line.words.first_mut()
        && dx >= line.rect.height
        && dx < word.rect.width
    {
        word.rect.x += dx;
        word.rect.width -= dx;
    }
    let dx = projection(right, true);
    if let Some(word) = line.words.last_mut()
        && dx >= line.rect.height
        && dx < word.rect.width
    {
        word.rect.width -= dx;
    }
}

/// Only the word boxes carry corrections until all consumers of the
/// original geometry, including the language router, have finished.
pub(crate) fn tighten(lines: &mut [Line]) {
    for line in lines {
        if line.confidence < 0.99
            || line.weakest < 0.90
            || line
                .words
                .iter()
                .any(|w| w.rect.y != line.rect.y || w.rect.height != line.rect.height)
        {
            continue;
        }
        let mut lo = line.rect.right();
        let mut hi = line.rect.x;
        for word in &line.words {
            lo = lo.min(word.rect.x);
            hi = hi.max(word.rect.right());
        }
        if lo < hi
            && lo >= line.rect.x
            && hi <= line.rect.right()
            && line.rect.width - (hi - lo) >= line.rect.height
        {
            line.rect.x = lo;
            line.rect.width = hi - lo;
        }
    }
}

fn render(tokens: &[Token], prep: &Prepared, literal: bool, alphabet: &[char]) -> Option<Line> {
    let rect = prep.content;
    let first = tokens.iter().position(|t| t.class != SPACE)?;
    let last = tokens.iter().rposition(|t| t.class != SPACE)?;
    let tokens = &tokens[first..=last];

    let weakest = tokens.iter().map(|t| t.probability).fold(1.0, f32::min);
    let words = words(tokens, prep, alphabet);
    let text = if !literal && let Some(fields) = spacing::columns(tokens, &words) {
        fields
    } else {
        tokens.iter().map(|t| alphabet[t.class]).collect()
    };
    Some(Line {
        text,
        rect,
        confidence: confidence(tokens),
        weakest,
        words,
    })
}

// A literal CTC path only needs the winner and its probability per frame.
// Retaining every logit of an 8192-class long line could exceed 200 MiB.
// Keep blanks and time steps until the overlapping windows have been joined.
pub(crate) fn winner(row: &[f32]) -> Option<(usize, f32)> {
    let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if best == row[0] || !best.is_finite() {
        return None;
    }
    let class = row.iter().position(|&v| v == best)?;
    Some((class, partition(row, best).recip()))
}

#[cfg(target_os = "macos")]
pub(crate) fn script_path(
    frames: impl Iterator<Item = Option<(usize, f32)>>,
    prep: &Prepared,
    alphabet: &[char],
    refine_cjk: bool,
) -> Option<Line> {
    let mut tokens = collapse(frames);
    if refine_cjk {
        cjk::resolve(&mut tokens, prep, alphabet);
    }
    render(&tokens, prep, true, alphabet)
}

fn collapse(frames: impl Iterator<Item = Option<(usize, f32)>>) -> Vec<Token> {
    let mut tokens: Vec<Token> = Vec::new();
    for (time, frame) in frames.enumerate() {
        let Some((class, probability)) = frame else {
            continue;
        };
        if let Some(prev) = tokens.last_mut()
            && prev.end == time
            && prev.class == class
        {
            prev.end += 1;
            if probability > prev.probability {
                prev.peak = time;
                prev.probability = probability;
            }
            continue;
        }
        tokens.push(Token {
            class,
            start: time,
            end: time + 1,
            peak: time,
            probability,
        });
    }
    tokens
}

// Each neglected term contributes at most exp(-16) to the normalizer.
fn partition(row: &[f32], best: f32) -> f32 {
    let mut sum = 0.0;
    let mut add = |&v: &f32| {
        let delta = v - best;
        if delta > -16.0 {
            sum += delta.exp();
        }
    };
    // A peaked CTC row has few plausible alternatives. Check sixteen logits
    // in parallel, summing only the active groups in the original order.
    let (groups, tail) = row.as_chunks::<16>();
    for group in groups {
        if group.iter().fold(false, |any, &v| any | (v - best > -16.0)) {
            group.iter().for_each(&mut add);
        }
    }
    tail.iter().for_each(&mut add);
    sum
}

/// Geometric mean of the per-character probabilities. A long blank
/// margin must not boost this score. It is not a calibrated exact-line rate.
fn confidence(tokens: &[Token]) -> f32 {
    let log_sum: f32 = tokens.iter().map(|t| t.probability.ln()).sum();
    (log_sum / tokens.len() as f32).exp()
}

fn words(tokens: &[Token], prep: &Prepared, alphabet: &[char]) -> Vec<Word> {
    let rect = prep.content;
    let mut words = Vec::new();
    let mut start = 0;
    let mut x = rect.x;
    while start < tokens.len() {
        let mut end = start + 1;
        while end < tokens.len() && tokens[end].class != SPACE {
            end += 1;
        }
        let mut next = end;
        while next < tokens.len() && tokens[next].class == SPACE {
            next += 1;
        }
        let (right, left) = if next == tokens.len() {
            (rect.right(), rect.right())
        } else {
            spacing::bounds(tokens, end, next, prep)
        };
        let right = right.max(x + 1).min(rect.right());
        words.push(Word {
            text: tokens[start..end]
                .iter()
                .map(|t| alphabet[t.class])
                .collect(),
            rect: Rect::new(x, rect.y, right - x, rect.height),
            confidence: confidence(&tokens[start..end]),
        });
        x = left.max(right).min(rect.right() - 1);
        start = next;
    }
    words
}
