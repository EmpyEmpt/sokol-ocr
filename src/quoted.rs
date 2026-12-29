//! Route the contents of quoted strings independently of the surrounding
//! identifier, punctuation, and numbers. Layout and language priors alone
//! cannot decide the script of a short literal inside a long line of code.

use crate::{
    Frame, Line, Rect,
    preprocess::{self, Prepared},
    script_router::Classifier,
};

pub(crate) struct Quote {
    outer: Rect,
    inner: Rect,
    reader: usize,
}

#[derive(Clone, Copy)]
struct Mark {
    x: usize,
    end: usize,
    top: u32,
    bottom: u32,
}

pub(super) fn span(row: &Prepared) -> Option<Rect> {
    let n = row.ink_width;
    if !(64..=1012).contains(&n) || row.left + n > row.width {
        return None;
    }
    // A matched pair of isolated strokes above the baseline. Merge the two
    // bars of a double quotation mark if the font leaves a thin gap.
    let mut mask = [0u32; 1024];
    let cols = &mut mask[..n];
    for (y, line) in row.data.chunks_exact(row.width).enumerate() {
        for (c, &v) in cols.iter_mut().zip(&line[row.left..]) {
            *c |= u32::from(v > -0.46) << y;
        }
    }
    let mut end = 0;
    let mut marks: Vec<Mark> = Vec::new();
    while end < n {
        let start = end + cols[end..].iter().take_while(|&&v| v == 0).count();
        end = start + cols[start..].iter().take_while(|&&v| v != 0).count();
        if start == end || start < 19 || end - start > 15 {
            continue;
        }
        let m = cols[start..end].iter().fold(0u32, |l, &r| l | r);
        let top = m.trailing_zeros();
        let bottom = 32 - m.leading_zeros();
        if bottom > 18 || top > 12 || !(3..=12).contains(&(bottom - top)) {
            continue;
        }
        if let Some(last) = marks.last_mut()
            && start - last.end <= 5
            && end - last.x <= 14
            && last.top.abs_diff(top) <= 1
            && last.bottom.abs_diff(bottom) <= 2
        {
            last.end = end;
            last.bottom = last.bottom.max(bottom);
        } else {
            marks.push(Mark {
                x: start,
                end,
                top,
                bottom,
            });
        }
    }
    let mut candidate = None;
    let (mut highest, mut second) = (u32::MAX, u32::MAX);
    for (idx, &a) in marks.iter().enumerate() {
        let width = a.end - a.x;
        if width < 4 || a.x < 32 || cols[a.x - 2] != 0 {
            continue;
        }
        for &b in &marks[idx + 1..] {
            if b.x < a.end + 14
                || b.end - b.x < 4
                || width.abs_diff(b.end - b.x) > 3
                || a.top.abs_diff(b.top) > 1
                || a.bottom.abs_diff(b.bottom) > 2
            {
                continue;
            }
            let x =
                |p: usize| row.content.x + ((p * row.content.width as usize + n / 2) / n) as u32;
            // The projected edge of a resampled quote can leave its last
            // antialiased pixel inside the body. Cut through the middle of
            // the blank band on each side so this sliver cannot turn into
            // an extra apostrophe after normalizing the body again.
            let between = &cols[a.end..b.x];
            let l = between.iter().take_while(|&&v| v == 0).count();
            let r = between.iter().rev().take_while(|&&v| v == 0).count();
            if l + r >= between.len() {
                continue;
            }
            let (left, right) = (x(a.end + l / 2), x(b.x - r / 2));
            if right.saturating_sub(left) < 6 {
                continue;
            }
            let top = a.top.max(b.top);
            if top >= highest {
                second = second.min(top);
                continue;
            }
            second = highest;
            highest = top;
            candidate = Some(Rect::new(
                left,
                row.content.y,
                right - left,
                row.content.height,
            ));
        }
    }
    // Detached strokes in Hebrew can form matching pairs lower than
    // both actual quotes. Multiple pairs near the same cap height
    // remain ambiguous, as in an object with quoted keys and values.
    if second.saturating_sub(highest) < 3 {
        return None;
    }
    candidate
}

pub(crate) fn plan(
    frame: Frame<'_>,
    chunks: &[(Rect, Vec<Prepared>)],
    readers: &mut [usize],
    classifier: &mut Classifier,
    external: &mut [Vec<Rect>; 8],
) -> Vec<Quote> {
    let mut quotes = Vec::new();
    for (index, (_, parts)) in chunks.iter().enumerate() {
        let [row] = parts.as_slice() else { continue };
        let Some(inner) = span(row) else { continue };
        let outer = row.content;
        let prefix = Rect::new(outer.x, outer.y, inner.x - outer.x, outer.height);
        let Some(a) = preprocess::prepare_parts(frame, prefix, false).pop() else {
            continue;
        };
        let Some(b) = preprocess::prepare_parts(frame, inner, false).pop() else {
            continue;
        };
        let pair = classifier.classify_with_margin(&[&a, &b]);
        let (reader, confidence) = pair[1];
        // A short bidirectional literal can have a small margin even
        // inside a very clear Latin identifier. The quote pair isolates
        // this script change independently of the direction of the row.
        let bidi = matches!(reader, 3 | 7) && pair[0].1 >= 8. && b.ink_width >= 48;
        if pair[0].0 != 0 || pair[0].1 < 3.0 || reader == 0 || (confidence < 2.2 && !bidi) {
            continue;
        }
        readers[index] = 0;
        external[reader].push(inner);
        quotes.push(Quote {
            outer,
            inner,
            reader,
        });
    }
    quotes
}

impl Quote {
    pub(crate) fn reader(&self) -> usize {
        self.reader
    }
}

fn splice(line: &mut Line, body: Line) -> Option<()> {
    let (left, tail) = line.text.split_once('"')?;
    let (quoted, right) = tail.rsplit_once('"')?;
    if left.trim().is_empty()
        || body.text.is_empty()
        || body.text.contains('"')
        || body.confidence < 0.7
        // The primary reader may already have a trustworthy literal.
        // An empty or truncated reading offers no such evidence.
        || (line.weakest > 0.95
            && quoted.chars().filter(|c| c.is_alphanumeric()).nth(1).is_some()
            && !body.text.contains(quoted)
            && body.weakest < 0.90
            && 5. * (1. - line.confidence) < 1. - body.confidence)
    {
        return None;
    }
    let first = line.words.iter().position(|w| w.text.contains('"'))?;
    let last = line.words.iter().rposition(|w| w.text.contains('"'))?;
    let mut words = body.words;
    let a = words.first_mut()?;
    let start = &line.words[first];
    let end = &line.words[last];
    let l = start.text.split_once('"')?.0;
    let r = end.text.rsplit_once('"')?.1;
    a.text = format!("{l}\"{}", a.text);
    let b = words.last_mut()?;
    b.text.push('"');
    b.text.push_str(r);
    // Keep words in logical order. In a right-to-left string, the first
    // spoken word can be at the right edge, so only extend boxes at the
    // physical edges of the string to cover the delimiters.
    let a = words.iter_mut().min_by_key(|w| w.rect.x)?;
    let leftmost = a.rect.x.min(start.rect.x);
    a.rect.width = a.rect.right() - leftmost;
    a.rect.x = leftmost;
    let b = words.iter_mut().max_by_key(|w| w.rect.right())?;
    b.rect.width = b.rect.right().max(end.rect.right()) - b.rect.x;
    line.text = format!("{left}\"{}\"{right}", body.text);
    line.words.splice(first..=last, words);
    line.weakest = line.weakest.min(body.weakest);
    line.confidence = line.confidence.min(body.confidence);
    Some(())
}

pub(crate) fn rejoin(lines: &mut Vec<Line>, start: usize, quotes: Vec<Quote>) {
    for q in quotes {
        let Some(i) = lines[start..].iter().position(|x| x.rect == q.inner) else {
            continue;
        };
        let body = lines.remove(start + i);
        if let Some(parent) = lines[start..].iter_mut().find(|x| x.rect == q.outer) {
            splice(parent, body);
        }
    }
}
