//! Exact reuse for a small region that cycles through previously seen states.
//! All pixels outside the region must equal the preceding reference.
//! That invariant makes the region a lossless key for the entire frame.

use super::{Plan, Rows};
use crate::{Frame, Line, Rect, Word};

const HISTORY: usize = 8;
const BYTES: usize = 256 * 1024;

#[derive(Default)]
pub(super) struct Recent {
    zone: Rect,
    states: Vec<State>,
}

struct State {
    pixels: Vec<u8>,
    lines: Vec<Line>,
    bytes: usize,
}

fn size(lines: &[Line]) -> usize {
    lines
        .iter()
        .map(|line| {
            size_of::<Line>()
                + line.text.len()
                + line
                    .words
                    .iter()
                    .map(|word| size_of::<Word>() + word.text.len())
                    .sum::<usize>()
        })
        .sum()
}

impl Recent {
    fn accepts(&self, plan: &Plan) -> bool {
        !plan.damage.is_empty() && self.zone.intersection(plan.damage) == Some(plan.damage)
    }

    fn find(&self, frame: Frame<'_>, plan: &Plan) -> Option<usize> {
        if self.states.is_empty() || !self.accepts(plan) {
            return None;
        }
        let zone = frame.crop(self.zone)?;
        let n = zone.width as usize * 4;
        let y = (plan.damage.y - self.zone.y + plan.damage.height / 2) as usize;
        let center = &zone.pixels[y * zone.stride..][..n];
        self.states.iter().rposition(|sample| {
            // Start at the edit for quick rejection. The whole region must
            // match, including alpha and every unchanged pixel in the margin.
            &sample.pixels[y * n..][..n] == center
                && sample
                    .pixels
                    .chunks_exact(n)
                    .zip(zone.pixels.chunks(zone.stride))
                    .all(|(stored, current)| stored == &current[..n])
        })
    }

    pub fn replay(
        &mut self,
        frame: Frame<'_>,
        plan: &Plan,
        previous: &Rows,
        lines: &mut Vec<Line>,
    ) -> bool {
        let Some(index) = self.find(frame, plan) else {
            return false;
        };
        let state = self.states.remove(index);
        let old = std::mem::replace(lines, state.lines);
        self.save(previous, &old, state.pixels);
        true
    }

    pub fn remember(&mut self, previous: &Rows, lines: &[Line], plan: &Plan) {
        if !self.accepts(plan) {
            self.states.clear();
            let [zone] = plan.regions.as_slice() else {
                return;
            };
            // Keep some space for taller letters, without copying all the
            // neighboring context that the detector needed for this read.
            let r = plan.damage;
            let pad = r.height.div_ceil(2);
            let strip = Rect::new(
                zone.x,
                r.y.saturating_sub(pad),
                zone.width,
                r.height + 2 * pad,
            );
            self.zone = zone.intersection(strip).unwrap_or_default();
            if !self.accepts(plan) {
                return;
            }
        }
        self.save(previous, lines, Vec::new());
    }

    fn save(&mut self, previous: &Rows, lines: &[Line], mut storage: Vec<u8>) {
        let pixels = self.zone.area() as usize * 4;
        let bytes = pixels + size(lines);
        if bytes > BYTES {
            return;
        }
        let mut total = self.states.iter().map(|s| s.bytes).sum::<usize>() + bytes;
        while self.states.len() >= HISTORY || total > BYTES {
            let removed = self.states.remove(0);
            total -= removed.bytes;
            storage = removed.pixels;
        }
        storage.clear();
        storage.reserve_exact(pixels);
        let x = self.zone.x as usize * 4;
        let n = self.zone.width as usize * 4;
        for row in &previous[self.zone.y as usize..self.zone.bottom() as usize] {
            storage.extend_from_slice(&row.bytes[x..x + n]);
        }
        self.states.push(State {
            pixels: storage,
            lines: lines.to_vec(),
            bytes,
        });
    }
}
