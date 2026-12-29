//! Resolve Latin/Cyrillic lookalikes only where the network itself offers
//! both readings. Digits and numeric separators are neutral.

use super::{ALPHABET, Prepared, Token, glyph};
use std::f32::consts::{LN_2, LN_10};
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Script {
    Latin,
    Cyrillic,
}
use Script::*;

impl Token {
    // Cover the Latin and Cyrillic blocks in the model alphabet. In particular,
    // accented letters supply Latin evidence, while symbols like µ stay neutral.
    fn script(&self) -> Option<Script> {
        match self.ch() {
            'A'..='Z'
            | 'a'..='z'
            | 'À'..='Ö'
            | 'Ø'..='ö'
            | 'ø'..='\u{024f}'
            | '\u{1e00}'..='\u{1eff}' => Some(Latin),
            '\u{0400}'..='\u{052f}' => Some(Cyrillic),
            _ => None,
        }
    }
}

const PAIRS: &[(char, char)] = &[
    ('A', 'А'),
    ('B', 'В'),
    ('C', 'С'),
    ('E', 'Е'),
    ('Ë', 'Ё'),
    ('H', 'Н'),
    ('I', 'І'),
    ('Ï', 'Ї'),
    ('K', 'К'),
    ('M', 'М'),
    ('O', 'О'),
    ('P', 'Р'),
    ('T', 'Т'),
    ('X', 'Х'),
    ('Y', 'Ү'),
    ('a', 'а'),
    ('c', 'с'),
    ('e', 'е'),
    ('ë', 'ё'),
    ('h', 'һ'),
    ('i', 'і'),
    ('ï', 'ї'),
    ('o', 'о'),
    ('p', 'р'),
    ('x', 'х'),
    ('y', 'у'),
];

fn alternatives() -> &'static [usize] {
    static MAP: OnceLock<Vec<usize>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = vec![0; ALPHABET.len()];
        for &(a, b) in PAIRS {
            if let (Some(i), Some(j)) = (
                ALPHABET.iter().position(|&x| x == a),
                ALPHABET.iter().position(|&x| x == b),
            ) {
                map[i] = j;
                map[j] = i;
            }
        }
        map
    })
}

pub(super) fn resolve(tokens: &mut [Token], logits: &[f32], prep: &Prepared) {
    let other = alternatives();
    let context = match anchors(tokens, other) {
        (true, false) => Some(Latin),
        (false, true) => Some(Cyrillic),
        _ => None,
    };
    let mut start = 0;
    for i in 0..=tokens.len() {
        if let Some(t) = tokens.get(i)
            && (t.ch().is_alphanumeric() || numeric_separator(tokens, i))
        {
            continue;
        }
        let left = start;
        start = i + 1;
        if i == left + 1
            && tokens[left].script() == Some(Cyrillic)
            && let Some(class) = latin_label(tokens, left, other, logits, prep)
        {
            tokens[left].select(logits, class);
            continue;
        }
        if let Some(script) = context
            && let Some(limit) = prose_word(tokens, left, i, other)
        {
            convert(&mut tokens[left..i], logits, other, script, limit);
            continue;
        }
        let word = &mut tokens[left..i];
        if word.len() < 2 || word.iter().all(|t| t.script() == word[0].script()) {
            continue;
        }
        // Keep alphanumeric IDs intact. In a name made of letters, a case
        // change can mark the beginning of a new word in a different script.
        let has_digits = word.iter().any(|t| t.ch().is_ascii_digit());
        for part in
            word.chunk_by_mut(|a, b| has_digits || !a.ch().is_lowercase() || !b.ch().is_uppercase())
        {
            resolve_part(part, logits, other, if has_digits { None } else { context });
        }
    }
}

// A single capital after a Latin label can be indistinguishable from a
// Cyrillic letter. Require a distinctive Latin word, no other Cyrillic
// context and a visible capital-height glyph for a lowercase reading.
fn latin_label(
    tokens: &[Token],
    i: usize,
    other: &[usize],
    logits: &[f32],
    prep: &Prepared,
) -> Option<usize> {
    if i < 3 || tokens[i - 1].ch() != ' ' || tokens.get(i + 1).is_some_and(|t| t.ch() != ' ') {
        return None;
    }
    let before = tokens[..i - 1].rsplit(|t| t.ch() == ' ').next()?;
    if before.len() < 2 || !before.iter().all(|t| t.script() == Some(Latin)) {
        return None;
    }
    // A word made entirely of lookalikes must strongly favor Latin as a whole.
    if before.iter().all(|t| other[t.class] != 0)
        && before
            .iter()
            .map(|t| t.margin(logits, other[t.class]))
            .sum::<f32>()
            < 4.0 * LN_10
    {
        return None;
    }
    if tokens
        .iter()
        .enumerate()
        .any(|(j, t)| j != i && t.script() == Some(Cyrillic) && other[t.class] == 0)
    {
        return None;
    }
    let t = &tokens[i];
    let upper = t.ch().to_uppercase().next()?;
    let &(letter, _) = PAIRS.iter().find(|&&(_, c)| c == upper)?;
    let class = t.alternative(logits, letter, 2.0 * LN_10)?;
    if t.ch().is_lowercase() {
        let glyph = glyph::measure(t, prep)?;
        if glyph.top > 6 || glyph.height < 17 {
            return None;
        }
    }
    Some(class)
}

// A one- or two-letter word may contain no distinctive glyphs of its own.
// Only infer its script in otherwise monolingual prose, with two independently
// identifiable neighboring words. Exclude all-caps keys, units and brands.
fn prose_word(tokens: &[Token], start: usize, end: usize, other: &[usize]) -> Option<f32> {
    // At a sentence start, two following lowercase words supply the same
    // independent evidence. Exclude initials, acronyms and identifiers.
    if start == 0
        && end == 2
        && tokens[0].ch().is_uppercase()
        && tokens[1].ch().is_lowercase()
        && tokens[..2].iter().all(|t| other[t.class] != 0)
        && tokens.get(2).is_some_and(|t| t.ch() == ' ')
    {
        let mut words = tokens[3..].split(|t| !t.ch().is_alphabetic());
        let mut anchor = || {
            words.next().is_some_and(|w| {
                w.len() >= 2
                    && w.iter().all(|t| t.ch().is_lowercase())
                    && w.iter().any(|t| other[t.class] == 0)
            })
        };
        if anchor() && anchor() {
            return Some(3.0 * LN_10);
        }
    }
    if !(1..=2).contains(&(end - start))
        || start < 3
        || end + 2 >= tokens.len()
        || tokens[start - 1].ch() != ' '
        || tokens[end].ch() != ' '
        || !tokens[end - 1].ch().is_lowercase()
        || tokens[start..end].iter().any(|t| other[t.class] == 0)
    {
        return None;
    }
    let before = tokens[start - 2].ch();
    let sentence = matches!(before, '.' | '!' | '?' | '…');
    if tokens[start].ch().is_uppercase() && !sentence {
        return None;
    }
    let punctuated = sentence || matches!(before, ',' | ';' | ':');
    let prefix = &tokens[..start - 1 - usize::from(punctuated)];
    let suffix = &tokens[end + 1..];
    let left = prefix.rsplit(|t| !t.ch().is_alphabetic()).next()?;
    let right = suffix.split(|t| !t.ch().is_alphabetic()).next()?;
    if [left, right]
        .iter()
        .any(|word| word.len() < 2 || !word.iter().any(|t| other[t.class] == 0))
    {
        return None;
    }
    // At clause boundaries the short word can be very confidently misread.
    // Inside a phrase it could also be a variable, so require a close call.
    Some(if punctuated { 4.0 * LN_10 } else { LN_10 })
}

// A timestamp or version can carry useful script evidence on either side
// of a numeric delimiter. Never change that delimiter or any digit.
fn numeric_separator(tokens: &[Token], i: usize) -> bool {
    i > 0
        && i + 1 < tokens.len()
        && tokens[i].ch().is_ascii_punctuation()
        && tokens[i - 1].ch().is_ascii_digit()
        && tokens[i + 1].ch().is_ascii_digit()
}

fn anchors(run: &[Token], other: &[usize]) -> (bool, bool) {
    let (mut latin, mut cyrillic) = (false, false);
    for t in run {
        if other[t.class] == 0 {
            match t.script() {
                Some(Latin) => latin = true,
                Some(Cyrillic) => cyrillic = true,
                None => {}
            }
        }
    }
    (latin, cyrillic)
}

fn resolve_part(run: &mut [Token], logits: &[f32], other: &[usize], context: Option<Script>) {
    // Distinctive letters of both scripts signal a genuinely mixed name.
    // For a run made solely of lookalikes, compare the joint likelihood
    // of the two uniform spellings before changing any character.
    let (wanted, max_margin) = match anchors(run, other) {
        (latin, cyrillic) if latin != cyrillic => {
            let script = if latin { Latin } else { Cyrillic };
            // At a case boundary the preceding script can leak into the
            // initial. A unanimous lowercase suffix with a distinctive
            // letter supplies stronger evidence than a mixed identifier.
            let initial = run.len() >= 3
                && run[0].ch().is_uppercase()
                && run[1..]
                    .iter()
                    .all(|t| t.ch().is_lowercase() && t.script() == Some(script));
            (script, if initial { 3.0 * LN_10 } else { 2.0 * LN_10 })
        }
        (false, false) => {
            let evidence: f32 = run
                .iter()
                .filter(|t| other[t.class] != 0)
                .map(|t| {
                    if t.script() == Some(Latin) {
                        t.margin(logits, other[t.class])
                    } else {
                        -t.margin(logits, other[t.class])
                    }
                })
                .sum();
            // Only break a close tie using a single-script line. A compound
            // name may already contain correctly spelled monolingual parts.
            if let Some(script) = context
                && evidence.abs() < LN_10
                && run.iter().any(|t| t.script() == Some(script))
            {
                (script, LN_10)
            } else if evidence.abs() > LN_2 {
                (
                    if evidence > 0.0 { Latin } else { Cyrillic },
                    evidence.abs().min(2.0 * LN_10),
                )
            } else {
                return;
            }
        }
        _ => return,
    };
    convert(run, logits, other, wanted, max_margin);
}

fn convert(run: &mut [Token], logits: &[f32], other: &[usize], wanted: Script, max_margin: f32) {
    // Leave the entire spelling alone if any replacement contradicts the
    // model too strongly. Partial conversion can create another mixed word.
    let change = |t: &Token| other[t.class] != 0 && t.script() != Some(wanted);
    if run
        .iter()
        .any(|t| change(t) && t.margin(logits, other[t.class]) > max_margin)
    {
        return;
    }
    for t in run.iter_mut().filter(|t| change(t)) {
        t.select(logits, other[t.class]);
    }
}
