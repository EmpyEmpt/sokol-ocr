//! An external reader accepts RGBA regions, while Sokol takes normalized
//! tensors. Share the detector and use the original masks, before any resizing,
//! to avoid making the external reader upsample a 32-pixel model input.
use super::Strip;
use crate::{Frame, Line, Rect};

const MAX_PIXELS: u32 = 4 * 1024 * 1024;

pub(crate) fn recognize_masks(
    strips: &[Vec<Strip>; 8],
    mut recognize: impl FnMut(Frame<'_>, &[Vec<Rect>; 8]) -> Result<Vec<Line>, String>,
) -> Result<Vec<Line>, String> {
    let mut pending = strips
        .iter()
        .enumerate()
        .flat_map(|(id, rows)| rows.iter().map(move |row| (id, row)))
        .peekable();
    let mut lines = Vec::new();
    while pending.peek().is_some() {
        let (mut width, mut height) = (0, 0);
        let mut regions: [Vec<Rect>; 8] = std::array::from_fn(|_| Vec::new());
        let mut rows = Vec::new();
        // Keep a white border between rows for background sampling. Bound
        // atlas memory even when a very wide label accompanies many short ones.
        while let Some(&(id, strip)) = pending.peek() {
            let w = strip.width;
            let h = strip.mask.len() as u32 / w;
            let next_width = width.max(w + 2);
            let next_height = height + h + 2;
            if !rows.is_empty() && (next_width * next_height > MAX_PIXELS || next_height > 65535) {
                break;
            }
            let rect = Rect::new(1, height + 1, w, h);
            regions[id].push(rect);
            rows.push((rect, strip));
            width = next_width;
            height = next_height;
            pending.next();
        }
        let stride = width as usize * 4;
        let mut rgba = vec![255; stride * height as usize];
        for &(rect, strip) in &rows {
            let start = rect.y as usize * stride + 4;
            for (dst, src) in rgba[start..]
                .chunks_mut(stride)
                .zip(strip.mask.chunks_exact(rect.width as usize))
            {
                for (p, &ink) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    p[..3].fill(255 - ink);
                }
            }
        }
        let frame = Frame::new(&rgba, width, height, stride)?;
        for mut line in recognize(frame, &regions)? {
            // External readers retain each input rect. Return a line tagged
            // exactly like its Sokol counterpart regardless of reader order.
            let index = rows
                .binary_search_by_key(&line.rect.y, |(rect, _)| rect.y)
                .map_err(|_| "Reader returned an unknown orientation region".to_owned())?;
            let (rect, strip) = rows[index];
            line.rect = strip.pixels.content;
            for word in &mut line.words {
                word.rect.x = word.rect.x.saturating_sub(rect.x);
            }
            lines.push(line);
        }
    }
    Ok(lines)
}
