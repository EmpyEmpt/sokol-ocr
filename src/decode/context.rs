//! Break close CTC ties using visible strokes and complete lexical units.
use super::{Prepared, Token, glyph};
use std::f32::consts::LN_10;

pub(super) fn resolve(tokens: &mut [Token], logits: &[f32], prep: &Prepared) {
    for word in tokens.split_mut(|t| t.ch() == ' ') {
        if (4..=10).contains(&word.len()) && word.iter().any(|t| matches!(t.ch(), 'O' | 'О')) {
            numeric(word, logits);
        }
    }
    for i in 0..tokens.len() {
        let c = tokens[i].ch();
        let wanted = match c {
            '•' => glyph::dot(tokens, i, logits, prep),
            'Є' | 'C' if i == 0 => glyph::euro(tokens, logits, prep),
            'I' | 'ş' | 'ș' => spelling(tokens, i, logits, prep),
            _ if i > 0 && c.is_uppercase() && tokens[i - 1].ch().is_lowercase() => {
                letter_case(tokens, i, logits, prep)
            }
            _ => None,
        };
        if let Some(class) = wanted {
            tokens[i].select(logits, class);
        }
    }
}

// One O or О inside an otherwise complete time, date or decimal amount.
// Parse the whole space-delimited token so paths, version tags and
// alphanumeric identifiers cannot qualify by a numeric substring.
fn numeric(word: &mut [Token], logits: &[f32]) {
    let (mut lengths, mut values) = ([0; 3], [0u32; 3]);
    let (mut field, mut sep, mut unknown) = (0, ' ', None);
    for (i, t) in word.iter().enumerate() {
        let digit = match t.ch() {
            'O' | 'О' if unknown.is_none() => {
                unknown = Some(i);
                0
            }
            c @ (':' | '.' | ',' | '/') if field < 2 && (field == 0 || sep == c) => {
                sep = c;
                field += 1;
                continue;
            }
            c if c.is_ascii_digit() => c as u32 - '0' as u32,
            _ => return,
        };
        if lengths[field] == 6 {
            return;
        }
        lengths[field] += 1;
        values[field] = values[field] * 10 + digit;
    }
    let Some(i) = unknown else { return };
    let plausible = match (sep, lengths) {
        (':', [1..=2, 2, 0 | 2]) => lengths[field] > 0 && values[1] < 60 && values[2] < 60,
        ('.' | '/', [2, 2, 2 | 4]) => {
            (1..=31).contains(&values[0]) && (1..=12).contains(&values[1])
        }
        ('.' | ',', [1..=6, 2, 0]) => i > 0,
        _ => false,
    };
    if plausible && let Some(zero) = word[i].alternative(logits, '0', 2.0 * LN_10) {
        word[i].select(logits, zero);
    }
}

// Only demote an isolated capital when the ink is visibly below cap
// height. Preserve camelCase, acronyms and punctuation in identifiers.
fn letter_case(tokens: &[Token], i: usize, logits: &[f32], prep: &Prepared) -> Option<usize> {
    let t = &tokens[i];
    let mut lower = t.ch().to_lowercase();
    let class = t.alternative(logits, lower.next()?, 2.0 * LN_10)?;
    if lower.next().is_some() {
        return None;
    }
    let g = glyph::measure(t, prep)?;
    if g.top < 7 || g.height > 19 {
        return None;
    }
    let (left, right) = tokens.split_at(i);
    let prefix = left.rsplit(|t| t.ch() == ' ').next()?;
    let suffix = right[1..]
        .split(|t| matches!(t.ch(), ' ' | '.' | ',' | '!' | '?'))
        .next()?;
    (prefix.len() + suffix.len() >= 3
        && prefix[0].ch().is_alphabetic()
        && prefix[1..]
            .iter()
            .chain(suffix)
            .all(|t| t.ch().is_lowercase()))
    .then_some(class)
}

// A change must improve the existing language profile. Only consider
// otherwise unambiguous orthography and visually confusable letters.
fn spelling(tokens: &[Token], i: usize, logits: &[f32], prep: &Prepared) -> Option<usize> {
    let c = tokens[i].ch();
    let alt = match c {
        'I' if i > 0 => 'l',
        'ş' => 'ș',
        'ș' => 'ş',
        _ => return None,
    };
    let pair = alt == 'l' && i == 1 && tokens[0].ch() == 'I' && tokens.get(2)?.ch() == ' ';
    let class = tokens[i].alternative(logits, alt, if pair { 3.0 * LN_10 } else { 2.0 * LN_10 })?;
    if pair {
        // French and Italian initial Il versus a Roman numeral. Require
        // following prose and a noticeably taller or lighter second stroke.
        let mut words = tokens[3..].split(|t| t.ch() == ' ');
        if !(0..2).all(|_| {
            words
                .next()
                .and_then(|w| w.first())
                .is_some_and(|t| t.ch().is_lowercase())
        }) {
            return None;
        }
        let (a, b) = (
            glyph::measure(&tokens[0], prep)?,
            glyph::measure(&tokens[1], prep)?,
        );
        if b.top >= a.top && b.mass >= a.mass * 0.85 {
            return None;
        }
    } else if alt == 'l' {
        // An internal I is common in identifiers. Limit this to accented
        // prose and require the corrected word to independently support
        // the language of its neighbors.
        let prev = tokens[i - 1].ch();
        if (prev != ' ' && prev.is_ascii())
            || !tokens.get(i + 1)?.ch().is_lowercase()
            || !tokens
                .iter()
                .any(|t| !t.ch().is_ascii() && t.ch().is_alphabetic())
        {
            return None;
        }
    }
    let revised: String = tokens
        .iter()
        .enumerate()
        .map(|(j, t)| if i == j { alt } else { t.ch() })
        .collect();
    let new = crate::language::detect(&revised);
    match (alt, new.language) {
        ('l', "it" | "fr") if pair && new.confidence >= 0.60 => {}
        ('l', _) if !pair && new.confidence >= 0.85 => {
            let at = revised.char_indices().nth(i)?.0;
            let start = revised[..at].rfind(' ').map_or(0, |p| p + 1);
            let word = revised[start..].split_whitespace().next()?;
            let d = crate::language::detect(word);
            if d.language != new.language
                || d.confidence < 0.85
                || !word.chars().all(|c| c.is_alphabetic())
            {
                return None;
            }
        }
        ('ș', "ro") | ('ş', "tr") if new.confidence >= 0.88 => {}
        _ => return None,
    }
    let original: String = tokens.iter().map(Token::ch).collect();
    (new.confidence > crate::language::detect(&original).confidence).then_some(class)
}
