//! A single weak letter can borrow evidence from the same word elsewhere
//! in the frame. Require a unique spelling, strong donor, compatible script
//! and agreement of the surrounding glyphs.
use super::visual::Mask;
use crate::{Frame, Line, language};

struct Entry<'a> {
    text: &'a str,
    count: usize,
    line: usize,
    word: usize,
}

fn length(text: &str) -> Option<usize> {
    let count = text.chars().count();
    ((4..=24).contains(&count)
        && text
            .chars()
            .all(|c| c.is_alphabetic() || matches!(c as u32, 0x0300..=0x036f | 0x094d | 0x09cd)))
    .then_some(count)
}

fn changed(a: &str, b: &str) -> Option<usize> {
    let mut diff = a
        .chars()
        .zip(b.chars())
        .enumerate()
        .filter(|(_, (x, y))| x != y);
    let (i, _) = diff.next()?;
    diff.next().is_none().then_some(i)
}

// A second prediction of the same glyph can appear after a brief blank.
fn duplicate(a: &str, b: &str) -> bool {
    let mut previous = None;
    for (at, c) in a.char_indices() {
        if previous == Some(c) && b.strip_prefix(&a[..at]) == Some(&a[at + c.len_utf8()..]) {
            return true;
        }
        previous = Some(c);
    }
    false
}

fn source(line: &Line, word: usize) -> Option<usize> {
    let raw = line.text.split_whitespace().nth(word)?;
    if raw != line.words[word].text {
        return None;
    }
    Some(raw.as_ptr() as usize - line.text.as_ptr() as usize)
}

pub(super) struct Edit {
    pub row: usize,
    word: usize,
    start: usize,
    replacement: String,
}

impl Edit {
    pub fn apply(self, lines: &mut [Line]) {
        let text = self.replacement;
        let line = &mut lines[self.row];
        let word = &mut line.words[self.word];
        let end = self.start + word.text.len();
        line.text.replace_range(self.start..end, &text);
        word.text = text;
    }
}

fn weak(line: &Line) -> bool {
    line.weakest < 0.95 && line.confidence >= 0.75
}

pub(super) fn find(frame: Frame<'_>, lines: &[Line], budget: &mut u64) -> Vec<Edit> {
    if !lines.iter().any(weak) {
        return Vec::new();
    }
    let mut donors = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        for (j, w) in line.words.iter().enumerate() {
            if w.confidence < 0.98 {
                continue;
            }
            let Some(count) = length(&w.text) else {
                continue;
            };
            if w.confidence.powi(count as i32) >= 0.98 {
                donors.push(Entry {
                    text: &w.text,
                    count,
                    line: i,
                    word: j,
                });
            }
        }
    }
    donors.sort_unstable_by_key(|entry| entry.count);
    let mut edits = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !weak(line) {
            continue;
        }
        'words: for (j, target) in line.words.iter().enumerate() {
            let Some(n) = length(&target.text) else {
                continue;
            };
            // For a geometric-mean score, the product of the probabilities
            // bounds the weakest letter. Skip a word if the uncertainty
            // belongs elsewhere in the line.
            if target.confidence.powi(n as i32) > line.weakest + 0.01 {
                continue;
            }
            let Some(start) = source(line, j) else {
                continue;
            };
            let repeat = line.words.len() > 1
                && line.weakest < 0.8
                && target
                    .text
                    .chars()
                    .zip(target.text.chars().skip(1))
                    .any(|(a, b)| a == b);
            let low = n - usize::from(repeat);
            let from = donors.partition_point(|entry| entry.count < low);
            let mut observed = None;
            let mut best: Option<(&str, Edit)> = None;
            for donor in donors[from..]
                .iter()
                .take_while(|entry| entry.count <= n)
                .take(256)
            {
                if donor.line == i {
                    continue;
                }
                let site = if donor.count == n {
                    let Some(site) = changed(&target.text, donor.text) else {
                        continue;
                    };
                    Some(site)
                } else if duplicate(&target.text, donor.text) {
                    None
                } else {
                    continue;
                };
                let example = &lines[donor.line];
                if language::detect(&target.text).script != language::detect(donor.text).script {
                    continue;
                }
                // Capitalization and accents legitimately vary between
                // headings, alternative languages and running text. Outside
                // a full matching label, require a weak word in a longer
                // context with at most 2:1 support for the current reading.
                let suffix = &line.text[start + target.text.len()..];
                let complete = example.text.len() == start + donor.text.len() + suffix.len()
                    && example.text.starts_with(&line.text[..start])
                    && example.text.ends_with(suffix)
                    && example.text.get(start..start + donor.text.len()) == Some(donor.text);
                if !complete
                    && (site.is_none()
                        || line.words.len() < 3
                        || line.weakest * 3. > 2.
                        || target.text.to_lowercase() == donor.text.to_lowercase())
                {
                    continue;
                }
                if observed.is_none() {
                    observed = Mask::from(frame, target.rect, budget);
                }
                let Some(a) = &observed else { continue 'words };
                let Some(b) = Mask::from(frame, example.words[donor.word].rect, budget) else {
                    continue;
                };
                if let Some(site) = site {
                    if a.compatible(&b, n, site) != Some(true) {
                        continue;
                    }
                } else if a.correlation(a.bounds, &b, b.bounds) < 0.70 {
                    continue;
                }
                if let Some((previous, _)) = &best
                    && *previous != donor.text
                {
                    continue 'words;
                }
                best = Some((
                    donor.text,
                    Edit {
                        row: i,
                        word: j,
                        start,
                        replacement: donor.text.to_owned(),
                    },
                ));
            }
            if let Some((_, edit)) = best {
                edits.push(edit);
                break;
            }
        }
    }
    edits
}
