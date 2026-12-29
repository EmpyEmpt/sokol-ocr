//! Offline language identification of recognized UI strings.
//!
//! The inputs are recognized strings and, optionally, their rectangles.
//! Quantized character n-grams distinguish languages sharing a script.
//! See `models/language` for the data, license and reconstruction procedure.

use serde::Serialize;

mod metadata;
mod supplement;
mod traditional;
mod witness;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Detection {
    /// ISO 639-1, `und` for insufficient evidence or `mul` for mixed text.
    pub language: &'static str,
    /// ISO 15924, with `Zyyy` for neutral text and `Zzzz` for unknown script.
    pub script: &'static str,
    /// Evidence strength in [0, 1], not a calibrated probability.
    pub confidence: f32,
    /// Short, weak, mixed or unsupported evidence.
    pub ambiguous: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct PageDetection {
    pub page: Detection,
    /// One result per input line, including blank lines, in input order.
    pub lines: Vec<Detection>,
}

/// ISO 639-1 output inventory, in model order.
pub const LANGUAGES: [&str; 24] = [
    "en", "es", "fr", "de", "pt", "it", "nl", "tr", "pl", "vi", "id", "cs", "sv", "ro", "ru", "uk",
    "zh", "ja", "ko", "ar", "hi", "bn", "th", "he",
];
const PROFILES: &[u8] = include_bytes!("../models/language/profiles.bin");
const SCRIPTS: [&str; 11] = [
    "Latn", "Cyrl", "Hans", "Jpan", "Kore", "Arab", "Deva", "Beng", "Thai", "Hebr", "Zzzz",
];
const LATIN: usize = 0;
const CYRILLIC: usize = 1;
const HAN: usize = 2;
const KANA: usize = 3;
const HANGUL: usize = 4;
const OTHER: usize = 10;
const NONE: Detection = Detection {
    language: "und",
    script: "Zyyy",
    confidence: 0.0,
    ambiguous: true,
};

#[inline]
fn script(c: char) -> Option<usize> {
    if c.is_ascii() {
        return c.is_ascii_alphabetic().then_some(LATIN);
    }
    if !c.is_alphabetic() {
        return None;
    }
    Some(match c as u32 {
        0x00c0..=0x024f | 0x1e00..=0x1eff | 0xff21..=0xff5a => LATIN,
        0x0400..=0x052f => CYRILLIC,
        0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x323af => HAN,
        0x3040..=0x30ff | 0x31f0..=0x31ff | 0xff66..=0xff9f => KANA,
        0x1100..=0x11ff | 0x3130..=0x318f | 0xac00..=0xd7af => HANGUL,
        0x0600..=0x06ff | 0x0750..=0x077f | 0x08a0..=0x08ff | 0xfb50..=0xfdff | 0xfe70..=0xfeff => {
            5
        }
        0x0900..=0x097f => 6,
        0x0980..=0x09ff => 7,
        0x0e00..=0x0e7f => 8,
        0x0590..=0x05ff | 0xfb1d..=0xfb4f => 9,
        // Combining marks and modifier letters without their base carry no script vote.
        0x0300..=0x036f | 0x02b0..=0x02ff | 0x00b5 => return None,
        _ => OTHER,
    })
}

fn script_for(lang: usize) -> usize {
    match lang {
        0..14 => LATIN,
        14..16 => CYRILLIC,
        _ => lang - 14,
    }
}

#[inline]
fn read_u32(pos: usize) -> u32 {
    u32::from_le_bytes(PROFILES[pos..pos + 4].try_into().unwrap())
}

// Return the single retained vote, if present, alongside the update.
// The n-gram loop only needs scores, so its callers discard the vote.
#[inline]
fn add_feature(key: u32, scores: &mut [u32; 16]) -> Option<u8> {
    let bucket = ((key >> 19) * 4) as usize;
    let mut at = read_u32(bucket) as usize;
    let end = read_u32(bucket + 4) as usize;
    while at < end {
        // Every feature has at least one byte of scores after its 3-byte header.
        let header = read_u32(at);
        let count = ((header >> 19) & 31) as usize;
        at += 3;
        if (header ^ key) & 0x7ffff == 0 {
            for &byte in &PROFILES[at..at + count] {
                scores[usize::from(byte >> 4)] += u32::from(byte & 15);
            }
            return (count == 1).then_some(PROFILES[at]);
        }
        at += count;
    }
    None
}

fn extend(hash: u32, c: char) -> u32 {
    (hash ^ c as u32).wrapping_mul(16777619)
}

// Distinctive orthography within the supported language inventory. One
// character should not overrule many words of contrary evidence.
fn unique_letter(c: char) -> Option<usize> {
    Some(match c {
        'ñ' => 1,
        'œ' => 2,
        'ß' => 3,
        'ĳ' => 6,
        'ğ' | 'ı' | 'ş' => 7,
        'ą' | 'ć' | 'ę' | 'ł' | 'ń' | 'ś' | 'ź' | 'ż' => 8,
        'đ' | 'ơ' | 'ư' | 'ạ'..='ỹ' => 9,
        'č' | 'ď' | 'ě' | 'ň' | 'ř' | 'š' | 'ť' | 'ů' | 'ž' => 11,
        'å' => 12,
        'ș' | 'ț' => 13,
        'ё' | 'ы' | 'э' | 'ъ' => 14,
        'ґ' | 'є' | 'і' | 'ї' => 15,
        _ => return None,
    })
}

fn profile(text: &str, family: usize) -> [u32; 16] {
    const SEED: u32 = 2166136261;
    let mut scores = [0; 16];
    let mut hints = 0u16;
    let mut whole = None;
    let mut exclusive = 0u16;
    let mut tokens = 0usize;
    let mut token = 0u32;
    let mut size = 0usize;
    let mut prev = [0; 3];
    let mut len = 0;
    for c in text.chars().chain([' ']) {
        let boundary = script(c) != Some(family);
        if family == HAN {
            if boundary {
                len = 0;
                continue;
            }
            let unigram = extend(SEED, c);
            add_feature(unigram, &mut scores);
            if len > 0 {
                add_feature(extend(prev[0], c), &mut scores);
            }
            prev[0] = unigram;
            len = 1;
            continue;
        }
        if len == 0 {
            if boundary {
                continue;
            }
            prev[0] = extend(SEED, ' ');
            token = prev[0];
            tokens += 1;
            size = 0;
            len = 1;
        }
        let lower = if boundary {
            ' '
        } else if c.is_ascii() {
            c.to_ascii_lowercase()
        } else if ('Ａ'..='ｚ').contains(&c) {
            ((c as u32 - 0xfee0) as u8 as char).to_ascii_lowercase()
        } else {
            c.to_lowercase().next().unwrap_or(c)
        };
        // Longer boundary-to-boundary features supplement ambiguous
        // character sequences. Shorter ones already occur in the n-grams.
        token = extend(token, lower);
        if boundary
            && size >= 3
            && let Some(byte) = add_feature(token, &mut scores)
        {
            exclusive |= 1 << (byte >> 4);
            whole = whole.max(Some(byte));
        }
        size += 1;
        for i in (0..len).rev() {
            let hash = extend(prev[i], lower);
            add_feature(hash, &mut scores);
            if i < 2 {
                prev[i + 1] = hash;
            }
        }
        prev[0] = extend(SEED, lower);
        if !lower.is_ascii() {
            add_feature(prev[0], &mut scores);
            if let Some(candidate) = unique_letter(lower) {
                hints |= 1 << candidate;
            }
        }
        len = if boundary { 0 } else { (len + 1).min(3) };
    }
    // Short labels give little independent evidence. Their overlapping
    // n-grams can all favor the same wrong language. Let an exclusive
    // word feature break a close contest when all such words agree.
    if tokens <= 3
        && exclusive.is_power_of_two()
        && let Some(byte) = whole
    {
        let language = usize::from(byte >> 4);
        let bonus = u32::from(byte & 15);
        let rival = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != language)
            .map(|(_, v)| *v)
            .max()
            .unwrap();
        if scores[language] <= rival && scores[language] + bonus > rival {
            scores[language] += bonus;
        }
    }
    if hints.is_power_of_two() {
        scores[hints.trailing_zeros() as usize] += 36;
    }
    scores
}

#[derive(Clone, Copy)]
struct Evidence {
    detection: Detection,
    supplemented: bool,
    winner: Option<usize>,
    letters: usize,
    scores: [u32; 16],
    family: usize,
}

fn classify(text: &str) -> Evidence {
    let mut counts = [0usize; SCRIPTS.len()];
    for c in text.chars() {
        if let Some(i) = script(c) {
            counts[i] += 1;
        }
    }
    // A single native syllable can identify a whole Han-heavy expression.
    if counts[KANA] > 0 || counts[HANGUL] > 0 {
        let family = if counts[KANA] >= counts[HANGUL] {
            KANA
        } else {
            HANGUL
        };
        counts[family] += counts[HAN];
        counts[HAN] = 0;
    }
    // A compact Latin acronym can be embedded in otherwise monolingual
    // text. Keep explicit dividers and short translated pairs intact.
    if (2..=6).contains(&counts[LATIN])
        && counts[CYRILLIC..OTHER].iter().sum::<usize>() >= counts[LATIN].max(4)
        && !text.contains(['|', '·', '•', '—', '/', '→'])
        && text
            .chars()
            .all(|c| c.is_ascii_uppercase() || script(c) != Some(LATIN))
    {
        counts[LATIN] = 0;
    }
    let family = counts.iter().enumerate().max_by_key(|(_, n)| *n).unwrap().0;
    let letters = counts[family];
    let mut result = Evidence {
        detection: NONE,
        supplemented: false,
        winner: None,
        letters,
        family,
        scores: [0; 16],
    };
    if letters == 0 {
        return result;
    }
    result.detection.script = SCRIPTS[family];
    counts[family] = 0;
    let second = counts.into_iter().max().unwrap();
    if second >= 2 && second * 5 >= letters {
        result.detection.language = "mul";
        result.detection.confidence = second as f32 / letters as f32;
        return result;
    }
    if family == OTHER {
        return result;
    }
    if family < KANA {
        result.scores = profile(text, family);
    }
    estimate(&mut result);
    result
}

#[inline]
fn estimate(result: &mut Evidence) {
    let family = result.family;
    let letters = result.letters;
    result.detection = Detection {
        script: SCRIPTS[family],
        ..NONE
    };
    result.winner = None;
    let (winner, confidence) = if family >= KANA {
        (family + 14, if letters > 1 { 0.995 } else { 0.72 })
    } else {
        let scores = &result.scores;
        let range = match family {
            LATIN => 0..14,
            CYRILLIC => 14..16,
            _ => 0..2,
        };
        let mut winner = range.start;
        let mut best = 0;
        let mut next = 0;
        for i in range {
            if scores[i] > best {
                next = best;
                best = scores[i];
                winner = i;
            } else {
                next = next.max(scores[i]);
            }
        }

        if best == next || (letters < 2 && family != HAN) {
            return;
        }
        let margin = (best - next) as f32;
        let scale = if family == HAN { 5.0 } else { 12.0 };
        let confidence = margin / (margin + scale);
        (if family == HAN { winner + 16 } else { winner }, confidence)
    };
    result.winner = Some(winner);
    result.detection = Detection {
        language: LANGUAGES[winner],
        script: SCRIPTS[script_for(winner)],
        confidence,
        ambiguous: confidence < 0.80 || letters < 2,
    };
}

// In a key/value assignment the quoted string carries the natural language.
// Keep prose containing a quotation intact.
fn literal(text: &str) -> Option<&str> {
    let (key, value) = text.split_once(['=', ':'])?;
    let key = key.trim().trim_matches(['"', '\'']);
    if key.is_empty()
        || !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return None;
    }
    let value = value.trim().trim_end_matches([',', ';']).trim_end();
    let quote = value.chars().next()?;
    if !matches!(quote, '"' | '\'' | '`') {
        return None;
    }
    value.strip_prefix(quote)?.strip_suffix(quote)
}

fn analyze(text: &str) -> Evidence {
    let text = literal(text).unwrap_or(text);
    let mut row = classify(text);
    if row.detection.language != "mul"
        && let Some((left, right)) = text.split_once(['|', '·', '•', '—', '/', '→'])
        && left.ends_with(' ')
        && right.starts_with(' ')
    {
        let a = classify(left);
        let b = classify(right);
        let confidence = a.detection.confidence.min(b.detection.confidence);
        // Script evidence can be decisive across a visible separator even
        // when a short label is ambiguous within its own language family.
        // Han characters may also be part of Japanese or Korean text.
        let sufficient =
            |side: &Evidence| side.letters >= 2 || (side.family == HAN && side.letters == 1);
        let incompatible = a.family != b.family
            && sufficient(&a)
            && sufficient(&b)
            && a.family.max(b.family) < OTHER
            && !matches!(
                (a.family, b.family),
                (HAN, KANA | HANGUL) | (KANA | HANGUL, HAN)
            );
        if incompatible || (a.winner != b.winner && confidence > 0.3) {
            row.winner = None;
            row.detection.language = "mul";
            row.detection.confidence = confidence;
            row.detection.ambiguous = true;
        }
    }
    row
}

impl Evidence {
    fn contextual(&self, prior: &[f32; LANGUAGES.len()], column: Option<usize>) -> Detection {
        let local = self.detection;
        if !local.ambiguous || self.family > HAN || self.letters == 0 || local.language == "mul" {
            return local;
        }
        let range = match self.family {
            LATIN => 0..14,
            CYRILLIC => 14..16,
            _ => 16..18,
        };
        let mut winner = range.start;
        let mut best = 0.0;
        let mut second: f32 = 0.0;
        // Han profiles use fewer grams per character than alphabetic text.
        let weight = match self.family {
            // Han labels can contain language-specific characters even
            // when only one or two glyphs are present. On pages with
            // evidence for both Chinese and Japanese, discount a general
            // page prior as the local margin grows. Keep direct support
            // from an aligned column or heading intact.
            HAN if column.is_none() && prior[16] > 0.0 && prior[17] > 0.0 => {
                0.4 * (1.0 - local.confidence)
            }
            HAN => 0.4,
            CYRILLIC => 0.8,
            _ => 1.0,
        };
        for i in range {
            let bonus = if column == Some(i) { 40.0 } else { 0.0 };
            let score = self.scores[i % 16] as f32 + (prior[i] + bonus) * weight;
            if score > best {
                second = best;
                best = score;
                winner = i;
            } else {
                second = second.max(score);
            }
        }
        if self.winner == Some(winner)
            || best == second
            || (prior[winner] == 0.0 && column != Some(winner))
        {
            return local;
        }
        let margin = best - second;
        Detection {
            language: LANGUAGES[winner],
            script: SCRIPTS[script_for(winner)],
            confidence: (margin / (margin + 12.0)).min(0.75),
            ambiguous: true,
        }
    }
}

/// Classify one OCR line without relying on the current system locale.
pub fn detect(text: &str) -> Detection {
    analyze(text).detection
}

/// Identify a page and its lines, using confident text as local context.
pub fn detect_page<'a>(lines: impl IntoIterator<Item = &'a str>) -> PageDetection {
    summarize(lines.into_iter().map(analyze).collect(), None)
}

/// Use aligned text columns to disambiguate weak labels on a mixed page.
pub fn detect_layout(lines: &[crate::Line]) -> PageDetection {
    summarize(
        lines.iter().map(|line| analyze(&line.text)).collect(),
        Some(lines),
    )
}

// Group a header and its description only when each is strictly nearer
// to the other than to the next aligned label. A regularly spaced table
// gives no such evidence. Baseline spacing depends on local text size.
fn collect_pairs(lines: &[crate::Line], group: &mut [usize], pairs: &mut Vec<(usize, usize)>) {
    let center = |i: usize| {
        let rect = lines[i].rect;
        rect.y.saturating_add(rect.height / 2)
    };
    group.sort_unstable_by_key(|&i| center(i));
    for (p, pair) in group.windows(2).enumerate() {
        let (i, j) = (pair[0], pair[1]);
        let a = lines[i].rect;
        let b = lines[j].rect;
        let distance = center(j) - center(i);
        if b.y >= a.bottom()
            && b.y - a.bottom() <= a.height.saturating_add(b.height)
            && (p == 0 || center(i) - center(group[p - 1]) > distance)
            && group
                .get(p + 2)
                .is_none_or(|&after| center(after) - center(j) > distance)
        {
            pairs.push((i, j));
        }
    }
}

// Adjacent lines can also be translations of each other. First verify
// that separate, confidently classified pairs in multiple languages
// support the same-language assumption on this particular page.
fn pair_hints(rows: &[Evidence], mut pairs: Vec<(usize, usize)>, hints: &mut [Option<usize>]) {
    // Equal-width rows could enter through both the left and right edge.
    pairs.sort_unstable();
    pairs.dedup();
    let mut total = 0;
    let mut agree = 0;
    let mut languages = 0u32;
    for &(i, j) in &pairs {
        let (a, b) = (&rows[i], &rows[j]);
        if !a.detection.ambiguous
            && !b.detection.ambiguous
            && let (Some(first), Some(second)) = (a.winner, b.winner)
        {
            total += 1;
            if first == second {
                agree += 1;
                languages |= 1 << first;
            }
        }
    }
    if agree < 3 || agree * 5 < total * 4 || languages.count_ones() < 2 {
        return;
    }
    for (i, j) in pairs {
        for (weak, anchor) in [(i, j), (j, i)] {
            if rows[weak].detection.ambiguous
                && !rows[anchor].detection.ambiguous
                && hints[weak].is_none()
            {
                hints[weak] = rows[anchor].winner;
            }
        }
    }
}

// Columns can be left- or right-aligned. Group near-coincident edges within
// roughly half a glyph, then require a consensus of several independent rows.
fn columns(lines: &[crate::Line], rows: &[Evidence]) -> Vec<Option<usize>> {
    let mut hints = vec![None; rows.len()];
    let mut pairs = Vec::new();
    let mut order: Vec<_> = (0..rows.len()).filter(|&i| rows[i].letters > 0).collect();
    for right in [false, true] {
        let edge = |i: usize| {
            let rect = lines[i].rect;
            if right { rect.right() } else { rect.x }
        };
        order.sort_unstable_by_key(|&i| edge(i));
        let mut rest = order.as_mut_slice();
        while let Some(&head) = rest.first() {
            let tolerance = (lines[head].rect.height / 2).max(2);
            let n = rest.partition_point(|&i| edge(i) - edge(head) <= tolerance);
            let (group, tail) = rest.split_at_mut(n);
            rest = tail;
            collect_pairs(lines, group, &mut pairs);
            if n < 3 {
                continue;
            }
            let mut votes = [0.0f32; LANGUAGES.len()];
            let mut support = [0usize; LANGUAGES.len()];
            let mut anchors = [0usize; LANGUAGES.len()];
            for &i in group.iter() {
                if let Some(lang) = rows[i].winner {
                    votes[lang] += rows[i].detection.confidence.powi(6);
                    support[lang] += 1;
                    anchors[lang] += usize::from(!rows[i].detection.ambiguous);
                }
            }
            let (leader, &best) = votes
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            // Ambiguous labels can outnumber reliable ones in a column.
            // Accept two confident votes only when no confident row disagrees.
            let total_anchors = anchors.iter().sum::<usize>();
            let strong = anchors
                .iter()
                .position(|&count| count >= 2 && count == total_anchors);
            let majority =
                (support[leader] >= 3 && best >= 0.5 && best > 0.75 * votes.iter().sum::<f32>())
                    .then_some(leader);
            // A long column can have just one decisive spelling. Back
            // it with a relative majority and at least three other labels
            // in the same language before using it as a contextual hint.
            let consensus = (total_anchors == 1
                && anchors[leader] == 1
                && support[leader] >= 4
                && support[leader] * 2 > n)
                .then_some(leader);
            if let Some(leader) = strong.or(majority).or(consensus) {
                for &i in group.iter() {
                    hints[i] = match hints[i] {
                        Some(other) if other != leader => None,
                        _ => Some(leader),
                    };
                }
            }
        }
    }
    // A label can also appear in a different control such as a toolbar.
    // Reuse a column hint only when all occurrences with evidence agree.
    let mut repeated = std::collections::HashMap::new();
    for (line, &hint) in lines.iter().zip(&hints) {
        if let Some(lang) = hint {
            repeated
                .entry(line.text.as_str())
                .and_modify(|previous| {
                    if *previous != Some(lang) {
                        *previous = None;
                    }
                })
                .or_insert(Some(lang));
        }
    }
    for (line, hint) in lines.iter().zip(&mut hints) {
        if hint.is_none()
            && let Some(&known) = repeated.get(line.text.as_str())
        {
            *hint = known;
        }
    }
    pair_hints(rows, pairs, &mut hints);
    hints
}

fn summarize(mut observations: Vec<Evidence>, layout: Option<&[crate::Line]>) -> PageDetection {
    if let [single] = observations.as_slice() {
        let mut tag = single.detection;
        if let Some(lines) = layout {
            supplement::qualify(&lines[0].text, single, &mut tag);
        }
        return PageDetection {
            page: tag,
            lines: vec![tag],
        };
    }
    // Give reliable lines more influence, while limiting the contribution
    // of a single long paragraph to the language of surrounding controls.
    let mut votes = [0f32; LANGUAGES.len()];
    let mut anchors = [0u32; LANGUAGES.len()];
    let mut mixed = 0;
    for row in &observations {
        if let Some(lang) = row.winner {
            anchors[lang] += u32::from(!row.detection.ambiguous);
            votes[lang] += row.detection.confidence.powi(6) * row.letters.min(24) as f32;
        } else if row.detection.language == "mul" {
            mixed += 1;
        }
    }
    let (leader, &best) = votes
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let total = votes.iter().sum::<f32>();
    let mut page = NONE;
    let family = script_for(leader);
    if best > 0.0 {
        let share = best / total;
        let multilingual = share < 0.75 || mixed as f32 * 6.0 > best;
        page = Detection {
            language: if multilingual {
                "mul"
            } else {
                LANGUAGES[leader]
            },
            script: SCRIPTS[family],
            confidence: if multilingual {
                1.0 - share
            } else {
                share.min(best / 10.0)
            },
            ambiguous: multilingual || share < 0.8 || best < 10.0,
        };
    } else if mixed > 0 {
        page.language = "mul";
    }
    // With few repeated languages, the page offers little evidence
    // for a weak label. Count pairs of confident lines that agree.
    let count = anchors.iter().sum::<u32>() as f32;
    let strength = if count >= 2.0 && page.ambiguous {
        let pairs = anchors
            .iter()
            .map(|&n| n as f32 * n.saturating_sub(1) as f32)
            .sum::<f32>();
        let agreement = pairs / (count * (count - 1.0));
        let uniform = 1.0 / LANGUAGES.len() as f32;
        // Give the page full weight at twice the baseline agreement
        // of two independent uniform draws from the language set.
        ((agreement - uniform) / uniform).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut prior = votes.map(|v| 11.0 * strength * v.ln_1p());
    // Scale the dominant-language prior smoothly. A small change in
    // confidence should not flip every weak label on a page at once.
    let support = best / (total + mixed as f32 * 6.0).max(10.0);
    prior[leader] += 28.0 * ((support - 0.5) / 0.3).clamp(0.0, 1.0);
    // Refine after the page vote. Extra evidence must not reinforce itself.
    if let Some(lines) = layout.filter(|_| page.ambiguous) {
        for (line, row) in lines.iter().zip(&mut observations) {
            supplement::refine(&line.text, row);
        }
    }
    let hints = layout
        .filter(|_| page.ambiguous)
        .map(|lines| columns(lines, &observations));
    let mut lines: Vec<Detection> = observations
        .iter()
        .enumerate()
        .map(|(i, row)| row.contextual(&prior, hints.as_ref().and_then(|h| h[i])))
        .collect();
    if let Some(layout) = layout.filter(|_| page.ambiguous) {
        witness::resolve(
            layout,
            &observations,
            &prior,
            hints.as_deref().unwrap_or(&[]),
            &mut lines,
        );
    }
    // Resolve every peer relationship before qualifying the output.
    // Confidence flags published for one label cannot steer another.
    if let Some(layout) = layout {
        for ((line, row), tag) in layout.iter().zip(&observations).zip(&mut lines) {
            supplement::qualify(&line.text, row, tag);
        }
        traditional::review(layout, &observations, &mut page, &mut lines);
        metadata::review(layout, &observations, &mut lines);
    }
    PageDetection { page, lines }
}
