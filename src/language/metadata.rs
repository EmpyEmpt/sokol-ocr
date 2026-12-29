//! A filename, quantity or repeated field label inside a CJK line is not
//! always a second language. Require independent native lines on the page.

use super::{Detection, Evidence, HAN, HANGUL, SCRIPTS, classify, script};
use std::collections::HashMap;

fn field(text: &str) -> Option<(&str, &str)> {
    let (key, rest) = text.split_once([':', '='])?;
    if (3..=12).contains(&key.len())
        && key.starts_with(|c: char| c.is_ascii_lowercase())
        && key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && rest.starts_with(char::is_whitespace)
    {
        Some((key, rest.trim_start()))
    } else {
        None
    }
}

fn file(token: &str) -> bool {
    let Some((name, extension)) = token.rsplit_once('.') else {
        return false;
    };
    (2..=8).contains(&extension.len())
        && extension.bytes().all(|c| c.is_ascii_alphanumeric())
        && name.bytes().any(|c| c.is_ascii_digit() || c == b'_')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'))
}

fn quantity(token: &str, preceded_by_number: bool) -> bool {
    let unit = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
    (preceded_by_number || token.as_bytes().first().is_some_and(u8::is_ascii_digit))
        && (1..=2).contains(&unit.len())
        && (unit.bytes().all(|c| c.is_ascii_lowercase())
            || unit.bytes().all(|c| c.is_ascii_uppercase()))
}

fn supported(text: &str, keys: &HashMap<&str, usize>) -> bool {
    let mut found = false;
    let mut body = text;
    if let Some((key, rest)) = field(text)
        && keys.get(key).copied().unwrap_or_default() >= 3
        && classify(key).detection.ambiguous
    {
        found = true;
        body = rest;
    }
    let mut number = false;
    for word in body.split_whitespace() {
        let token = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
        if token.bytes().any(|c| c.is_ascii_alphabetic()) {
            if !file(token) && !quantity(token, number) {
                return false;
            }
            found = true;
        }
        number = !token.is_empty() && token.bytes().all(|c| c.is_ascii_digit() || c == b'.');
    }
    found
}

pub(super) fn review(layout: &[crate::Line], rows: &[Evidence], tags: &mut [Detection]) {
    let candidate = |row: &Evidence| {
        (HAN..=HANGUL).contains(&row.family) && row.detection.language == "mul" && row.letters >= 4
    };
    if rows.len() < 4 || !rows.iter().any(candidate) {
        return;
    }
    let mut counts = [0; 3];
    for tag in tags.iter() {
        match tag.language {
            "zh" => counts[0] += 1,
            "ja" => counts[1] += 1,
            "ko" => counts[2] += 1,
            _ => {}
        }
    }
    let Some(dominant) = counts.iter().position(|&n| n >= 3 && n * 2 > rows.len()) else {
        return;
    };
    // A translated pair in a multilingual list is more likely to be real.
    if counts[dominant] * 4 < 3 * counts.iter().sum::<usize>() {
        return;
    }
    let family = HAN + dominant;
    let mut keys = HashMap::new();
    for (line, row) in layout.iter().zip(rows) {
        if row.family == family
            && let Some((key, _)) = field(&line.text)
        {
            *keys.entry(key).or_default() += 1;
        }
    }
    for ((line, row), tag) in layout.iter().zip(rows).zip(tags) {
        if row.family != family || !candidate(row) || tag.language != "mul" {
            continue;
        }
        let text = &line.text;
        if text
            .chars()
            .any(|c| !c.is_ascii() && script(c).is_some_and(|s| s != family && s != HAN))
        {
            continue;
        }
        if !text.bytes().any(|c| c.is_ascii_alphabetic()) {
            continue;
        }
        // Preserve a separate all-Han phrase next to a Kana or Hangul
        // translation even when a quantity or filename appears too.
        let paired = family != HAN
            && text.split(['|', '·', '•', '—', '/', '→']).any(|side| {
                side.chars().filter(|&c| script(c) == Some(HAN)).count() >= 2
                    && !side.chars().any(|c| script(c) == Some(family))
            });
        if !paired && supported(text, &keys) {
            *tag = Detection {
                language: ["zh", "ja", "ko"][dominant],
                script: SCRIPTS[family],
                confidence: (counts[dominant] as f32 / rows.len() as f32).min(0.75),
                ambiguous: true,
            };
        }
    }
}
