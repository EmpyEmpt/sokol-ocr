//! Traditional forms can look Japanese to a predominantly Simplified
//! Chinese profile. Only rescore language evidence, never the OCR text.

use super::{Detection, Evidence, HAN, HANGUL, KANA, SCRIPTS, estimate, profile, supplement};

// Each group of 64 code points has a 16-bit base index and two masks.
// One lists single-target Simplified mappings and one marks Traditional
// forms outside Japanese JIS X 0208 and the Korean name repertoire. The
// mapped value's high bit is a broader marker excluding common Japanese forms.
fn variant(c: char) -> Option<(char, bool, bool)> {
    if !('一'..='\u{9fff}').contains(&c) {
        return None;
    }
    let table = supplement::variants();
    let code = c as usize - 0x4e00;
    let pos = (code >> 6) * 18;
    let mask = u64::from_le_bytes(table[pos + 2..pos + 10].try_into().unwrap());
    let bit = 1u64 << (code & 63);
    if mask & bit == 0 {
        return None;
    }
    let base = u16::from_le_bytes(table[pos..pos + 2].try_into().unwrap());
    let rank = (mask & (bit - 1)).count_ones();
    let at = (0x5200 / 64) * 18 + 2 * (usize::from(base) + rank as usize);
    let value = u16::from_le_bytes(table[at..at + 2].try_into().unwrap());
    let mapped = char::from_u32(0x4e00 + u32::from(value & 0x7fff))?;
    let rare = u64::from_le_bytes(table[pos + 10..pos + 18].try_into().unwrap());
    Some((mapped, value & 0x8000 != 0, rare & bit != 0))
}

pub(super) fn review(
    layout: &[crate::Line],
    rows: &[Evidence],
    page: &mut Detection,
    tags: &mut [Detection],
) {
    if rows.len() < 3 || !rows.iter().any(|r| r.family == HAN && r.letters >= 2) {
        return;
    }
    let mut anchors = 0;
    let mut competing = 0;
    let mut han = 0;
    let mut support = 0;
    let mut first = None;
    let mut diverse = false;
    let mut distinctive = false;
    let mut changes = Vec::new();
    let mut normalized = String::new();
    for (i, (line, row)) in layout.iter().zip(rows).enumerate() {
        if row.letters < 2 {
            continue;
        }
        if matches!(row.family, KANA | HANGUL) {
            competing += 1;
        }
        if row.family != HAN || row.detection.language == "mul" {
            continue;
        }
        han += 1;
        let text = super::literal(&line.text).unwrap_or(&line.text);
        let mut marker = None;
        let mut rare = false;
        let mut last = 0;
        normalized.clear();
        for (offset, c) in text.char_indices() {
            if let Some((simple, marked, unique)) = variant(c) {
                normalized.push_str(&text[last..offset]);
                normalized.push(simple);
                last = offset + c.len_utf8();
                if marked {
                    rare |= unique;
                    marker = Some(c);
                }
            }
        }
        let mut local = *row;
        if last > 0 {
            normalized.push_str(&text[last..]);
            local.scores = profile(&normalized, HAN);
            estimate(&mut local);
        }
        let score = local.detection;
        if score.language != "zh" {
            continue;
        }
        if score.confidence >= 0.5 {
            support += 1;
            if let Some(c) = marker {
                anchors += 1;
                distinctive |= rare;
                diverse |= *first.get_or_insert(c) != c;
            }
        }
        if last > 0 && tags[i].language == "ja" {
            changes.push((i, score.confidence));
        }
    }

    // Isolated Han spellings and names can be shared across languages.
    // Require distinct markers on several lines, a majority of Chinese
    // profile votes and little conflicting evidence from Kana or Hangul.
    if !distinctive || !diverse || anchors < 3 || anchors < 3 * competing || support * 2 <= han {
        return;
    }
    let chinese = |confidence: f32| Detection {
        language: "zh",
        script: SCRIPTS[HAN],
        confidence: confidence.min(0.75),
        ambiguous: true,
    };
    for (i, confidence) in changes {
        tags[i] = chinese(confidence);
    }
    // A translated column need not be representative of the whole page.
    if matches!(page.language, "ja" | "mul")
        && tags.iter().filter(|t| t.language == "zh").count() * 4 >= rows.len() * 3
    {
        *page = chinese(support as f32 / rows.len() as f32);
    }
}
