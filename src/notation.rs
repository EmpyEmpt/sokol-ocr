//! Optional visual recovery of superscript and subscript digits in words.
//! The base line readers do not have these classes. No text lexicon is used.

mod shape;

use crate::{Frame, Line, Word, preprocess};
use serde::Serialize;
use shape::{FEATURES, WordMask};
use std::time::Instant;

const MARKS: [char; 24] = [
    '⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹', '⁺', '⁻', '₀', '₁', '₂', '₃', '₄', '₅', '₆',
    '₇', '₈', '₉', '₊', '₋',
];
const PARAMETERS: usize = (FEATURES + 1) * 80 + 81 * 48 + 49 * 25;

static WEIGHTS: [f32; PARAMETERS] = {
    let source: &[u8; PARAMETERS * 4] = include_bytes!("../training/notation/notation.f32");
    let mut weights = [0.0; PARAMETERS];
    let mut i = 0;
    while i < PARAMETERS {
        let j = i * 4;
        weights[i] = f32::from_le_bytes([source[j], source[j + 1], source[j + 2], source[j + 3]]);
        i += 1;
    }
    weights
};

/// Time includes mask extraction, feature sampling and text replacement.
#[derive(Clone, Copy, Default, Debug, Serialize)]
pub struct Stats {
    pub words: usize,
    pub classified: usize,
    pub replaced: usize,
    pub elapsed_us: u64,
}

fn linear<const O: usize>(x: &[f32], weights: &mut &[f32]) -> [f32; O] {
    let (matrix, rest) = weights.split_at(x.len() * O);
    let (bias, rest) = rest.split_first_chunk::<O>().unwrap();
    *weights = rest;
    let mut y = *bias;
    for (&v, row) in x.iter().zip(matrix.as_chunks::<O>().0) {
        if v > 0.0 {
            for (dst, &w) in y.iter_mut().zip(row) {
                *dst += v * w;
            }
        }
    }
    y
}

#[derive(Clone, Copy)]
struct Mark {
    glyph: char,
    raised: bool,
    margin: f32,
}

impl Mark {
    fn digit(self) -> bool {
        !matches!(self.glyph, '⁺' | '⁻' | '₊' | '₋')
    }
}

fn decide(features: [u8; FEATURES]) -> Option<Mark> {
    let mut weights = WEIGHTS.as_slice();
    let x = features.map(|v| v as f32 * (1.0 / 255.0));
    let a = linear::<80>(&x, &mut weights);
    let b = linear::<48>(&a, &mut weights);
    let logits = linear::<25>(&b, &mut weights);
    let mut best = 0;
    let mut second = f32::NEG_INFINITY;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            second = logits[best];
            best = i;
        } else {
            second = second.max(logits[i]);
        }
    }
    let cut = if matches!(best, 11 | 12 | 23 | 24) {
        1.0
    } else {
        3.0
    };
    if best == 0 || logits[best] - second < cut {
        return None;
    }
    Some(Mark {
        glyph: MARKS[best - 1],
        raised: best <= 12,
        margin: logits[best] - logits[0],
    })
}

fn base(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || c.is_alphabetic()
            && matches!(c,'\u{00C0}'..='\u{024F}'|'\u{0370}'..='\u{052F}'|'\u{1E00}'..='\u{1EFF}')
}

fn recover(frame: Frame<'_>, word: &Word, stats: &mut Stats) -> Option<String> {
    let r = word.rect;
    if !(7..=112).contains(&r.height)
        || !(5..=1536).contains(&r.width)
        || r.right() > frame.width
        || r.bottom() > frame.height
        || word.text.len() > 192
    {
        return None;
    }
    let mut letters: Vec<char> = word.text.chars().collect();
    let m = letters.len();
    if !(1..=48).contains(&m)
        || !letters.iter().any(|&v| base(v))
        || letters.iter().any(|v| MARKS.contains(v))
    {
        return None;
    }
    // The dot or stem of ordinary lowercase type can look like a small
    // shifted numeral beside a tall neighbor, especially in condensed text.
    // Leave confidently decoded prose and identifiers alone.
    if m >= 3
        && word.confidence >= 0.80
        && letters.iter().all(|v| v.is_alphabetic())
        && letters.iter().any(|v| v.is_lowercase())
    {
        return None;
    }
    stats.words += 1;
    let mask = preprocess::make_mask(frame, r);
    let peak = preprocess::ink_level(&mask);
    let view = WordMask::new(&mask, r.width as usize, peak)?;
    let n = view.spans.len();
    if n > m + 2 || m > n + 1 {
        return None;
    }
    let mut marks = [None; 50];
    let h = view.height;
    for i in 1..n {
        let s = view.spans[i];
        let prev = view.spans[i - 1];
        // Adjacent small type can carry an exponent sign or another digit.
        // A subscript in some typefaces is visibly smaller than the base
        // glyph but its bottom edge ends on the ordinary baseline.
        let continued = marks[i - 1].is_some();
        let above = (s.bottom - view.top) * 5 <= h * 4
            && (s.top - view.top) * 2 <= h
            && (continued || s.bottom < prev.bottom);
        let compact = (s.bottom - s.top) * 5 <= 3 * h
            && (s.end - s.x) * 2 <= h
            && view.spans[i.saturating_sub(3)..i]
                .iter()
                .any(|a| a.bottom.abs_diff(s.bottom) <= 1 && (a.bottom - a.top) * 4 >= 3 * h);
        let below = (s.top - view.top) * 4 >= h
            && ((s.bottom - view.top) * 5 >= h * 4 && (continued || s.bottom > prev.bottom)
                || compact);
        if !(above || below) {
            continue;
        }
        let Some(features) = view.features(i) else {
            continue;
        };
        stats.classified += 1;
        if let Some(mark) = decide(features)
            && ((mark.raised && above) || (!mark.raised && below))
        {
            marks[i] = Some(mark);
        }
    }
    let mut changed = false;
    let mut i = 1;
    while i < n {
        let start = i;
        i += 1;
        let Some(first) = marks[start] else { continue };
        while i < n
            && marks[i].is_some_and(|m| m.raised == first.raised)
            && (view.spans[i].x - view.spans[i - 1].end) * 2 <= h
        {
            i += 1;
        }
        // Assignment is ordinal for one visible span per decoded scalar.
        // If a glyph is missing between two full-height neighbors, add it
        // without replacing either neighbor. For other count mismatches
        // align a suffix only. Never shorten the text to force a match.
        let insert = n == m + 1
            && i == start + 1
            && i < n
            && [view.spans[start - 1], view.spans[i]]
                .iter()
                .all(|a| (a.bottom - a.top) * 3 >= h * 2);
        if n != m && !insert && (i != n || start > m) {
            continue;
        }
        let from = start + m.saturating_sub(n);
        if !(base(letters[from - 1]) || matches!(letters[from - 1], ')' | ']')) {
            continue;
        }
        let run = &marks[start..i];
        let old = &letters[from..if insert {
            from
        } else if n == m {
            i
        } else {
            m
        }];
        if !run.iter().flatten().any(|v| v.digit()) || run.len() > 4 {
            continue;
        }
        // A traditional old-style numeral may descend below its neighbors.
        // Preserve highly confident digit reads in this ambiguous case.
        if old.iter().any(char::is_ascii_digit)
            && (word.confidence >= 0.995 && !first.raised || word.confidence >= 0.94 && m > 3)
        {
            continue;
        }
        if word.confidence >= 0.90 && old.iter().any(|v| v.is_lowercase()) {
            continue;
        }
        if n > m && old.is_empty() && letters[from - 1].is_ascii_digit() && first.digit() {
            continue;
        }
        if run.iter().flatten().enumerate().any(|(j, mark)| {
            // The neighboring digit supplies the vertical role of a thin sign.
            let required = if !mark.digit() {
                1.5
            } else if old.get(j).is_none_or(|c| c.is_alphabetic()) {
                8.0
            } else {
                6.5
            };
            mark.margin < required
        }) {
            continue;
        }
        let end = from + old.len();
        letters.splice(from..end, run.iter().flatten().map(|m| m.glyph));
        stats.replaced += run.len();
        changed = true;
        if insert {
            break;
        }
    }
    changed.then(|| letters.into_iter().collect())
}

/// Refine in-place only after final line selection. Caller supplies the same
/// frame and coordinate system as the word boxes. Leave literal reads alone.
pub fn refine(frame: Frame<'_>, lines: &mut [Line]) -> Stats {
    let start = Instant::now();
    let mut stats = Stats::default();
    if frame.validate().is_err() {
        return stats;
    }
    for line in lines {
        if !line
            .text
            .split_whitespace()
            .eq(line.words.iter().map(|w| w.text.as_str()))
        {
            continue;
        }
        let mut tail = line.text.as_str();
        let mut edits = Vec::new();
        for word in &mut line.words {
            tail = tail.trim_start();
            let at = line.text.len() - tail.len();
            let end = at + word.text.len();
            tail = &tail[word.text.len()..];
            if let Some(text) = recover(frame, word, &mut stats) {
                word.text = text;
                edits.push((at..end, word.text.as_str()));
            }
        }
        for (range, replacement) in edits.into_iter().rev() {
            line.text.replace_range(range, replacement);
        }
    }
    stats.elapsed_us = start.elapsed().as_micros() as u64;
    stats
}
