//! Additional source-level evidence for ambiguous, mixed-page decisions.
//! Keep the standalone score used inside OCR decoding unchanged.

use super::{Detection, Evidence, HAN, extend, script};

const DATA: &[u8] = include_bytes!("../../models/language/context.bin");
const SEED: u32 = 2166136261;
const SIZE: usize = 8192;
const START: usize = (SIZE + 1) * 2;

// The last bucket offset counts the u32 records before the Han table.
// Older profiles stop here, so check both boundaries before compilation
// can succeed. The table contains 328 block headers and 2,631 mappings.
const VARIANTS_START: usize = {
    let count = u16::from_le_bytes([DATA[START - 2], DATA[START - 1]]) as usize;
    let offset = START + 4 * count;
    assert!(
        DATA.len() == 271_996 && offset + 328 * 18 + 2_631 * 2 == DATA.len(),
        "models/language/context.bin does not match the Han variant table"
    );
    offset
};

// The high 13 hash bits select two adjacent u16 offsets. Each u32
// record stores the remaining 19 bits, a conflict-support flag, a
// reserved bit, a four-bit language, six-bit score and phrase-only flag.
#[inline]
fn records(hash: u32) -> impl Iterator<Item = u32> {
    let key = hash & 0x7ffff;
    let i = (hash >> 19) as usize * 2;
    let index = u32::from_le_bytes(DATA[i..i + 4].try_into().unwrap());
    let start = START + ((index & 0xffff) as usize) * 4;
    let end = START + ((index >> 16) as usize) * 4;
    DATA[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .filter(move |value| value & 0x7ffff == key)
}

#[inline]
fn add(scores: &mut [u32; 16], hash: u32, phrase: bool) -> bool {
    let mut changed = false;
    for value in records(hash) {
        let vote = (value >> 25) & 63;
        if vote != 0 && (phrase || value >> 31 == 0) {
            scores[((value >> 21) & 15) as usize] += vote;
            changed = true;
        }
    }
    changed
}

fn words(text: &str, family: usize) -> impl Iterator<Item = (u32, usize)> {
    let mut chars = text.chars().chain([' ']);
    std::iter::from_fn(move || {
        let mut token = extend(SEED, ' ');
        let mut n = 0;
        for c in chars.by_ref() {
            if script(c) == Some(family) {
                let lower = if c.is_ascii() {
                    c.to_ascii_lowercase()
                } else {
                    c.to_lowercase().next().unwrap_or(c)
                };
                token = extend(token, lower);
                n += 1;
            } else if n > 0 {
                return Some((extend(token, ' '), n));
            }
        }
        None
    })
}

// A string of overlapping character features can produce a large
// margin for a spelling also used by a rival locale. Require the same
// rival to have source support for every word of a short label.
fn disputed(text: &str, row: &Evidence) -> bool {
    if row.family >= HAN || !(3..=75).contains(&row.letters) {
        return false;
    }
    let Some(winner) = row.winner else {
        return false;
    };
    let mut rivals = !(1u16 << winner);
    let mut count = 0;
    for (hash, n) in words(super::literal(text).unwrap_or(text), row.family) {
        count += 1;
        if count > 3 || !(3..=25).contains(&n) {
            return false;
        }
        let mut mask = 0u16;
        for value in records(hash) {
            if value & (1 << 19) != 0 {
                mask |= 1 << ((value >> 21) & 15);
            }
        }
        rivals &= mask;
        if rivals == 0 {
            return false;
        }
    }
    count > 0
}

pub(super) fn qualify(text: &str, row: &Evidence, tag: &mut Detection) {
    // Additional votes can break a tie or inform a neighbor, but
    // overlapping training sources do not constitute independent proof.
    if !tag.ambiguous && (row.supplemented || disputed(text, row)) {
        tag.ambiguous = true;
        tag.confidence = tag.confidence.min(0.75);
    }
}

pub(super) fn refine(text: &str, row: &mut Evidence) {
    if row.family > HAN
        || row.letters < 2
        || !row.detection.ambiguous
        || row.detection.language == "mul"
    {
        return;
    }
    let original = row.winner;
    let text = super::literal(text).unwrap_or(text);
    let mut changed = false;
    if row.family == HAN {
        let mut last = None;
        for c in text.chars() {
            if script(c) != Some(HAN) {
                last = None;
                continue;
            }
            let token = extend(SEED, c);
            changed |= add(&mut row.scores, token, false);
            if let Some(prev) = last {
                changed |= add(&mut row.scores, extend(prev, c), false);
            }
            last = Some(token);
        }
    } else {
        // Shared terms may corroborate a second word. Limit these
        // votes to short phrases so boilerplate cannot drown out prose.
        let count = text
            .split_whitespace()
            .filter(|w| w.chars().any(|c| script(c) == Some(row.family)))
            .take(4)
            .count();
        if count > 3 {
            return;
        }
        let phrase = count > 1;
        for (hash, n) in words(text, row.family) {
            if n >= 3 {
                changed |= add(&mut row.scores, hash, phrase);
            }
        }
    }
    if changed {
        row.supplemented = true;
        super::estimate(row);
        // A lexical correction must never create a new hard anchor.
        // Han revisions instead update character and repertoire data.
        if row.family != HAN && original != row.winner {
            row.detection.confidence = row.detection.confidence.min(0.75);
            row.detection.ambiguous = true;
        }
    }
}

pub(super) fn variants() -> &'static [u8] {
    &DATA[VARIANTS_START..]
}
