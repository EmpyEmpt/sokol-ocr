//! Low-resolution visual script classification. Its output selects a reader,
//! never a language tag. The tagger only uses the subsequently recognized text.
//! Folded weights from training/router/{fit,compact}.py, stored in OHWI order.

use crate::cpu::matmul::matmul;
use crate::preprocess::Prepared;
use std::sync::OnceLock;

#[cfg(sokol_sme_router)]
mod sme;

const MODEL: &[u8; 210752] = include_bytes!("../models/router.f32");
const SURVEY: &[u8; 118400] = include_bytes!("../models/router-compact.f32");
const UPRIGHT: &[u8; 209192] = include_bytes!("../models/upright.f32");
const H: usize = 16;
const W: usize = 96;
const BATCH: usize = 8;
const CLASSES: usize = 8;

fn read_weights(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

// The heading model is trained on both directions around the same center.
// An off-center margin would leak which side the original crop started on.
fn center(image: &mut [f32]) {
    let (mut left, mut right) = (W as isize, -1_isize);
    for row in image.as_chunks::<W>().0 {
        if let Some(i) = row.iter().position(|&x| x > 16. / 255.) {
            left = left.min(i as isize);
        }
        if let Some(i) = row.iter().rposition(|&x| x > 16. / 255.) {
            right = right.max(i as isize);
        }
    }
    let by = (left + right - (W - 1) as isize)
        .div_euclid(2)
        .rem_euclid(W as isize);
    for row in image.as_chunks_mut::<W>().0 {
        row.rotate_left(by as usize);
    }
}

fn downsample(src: &Prepared, image: &mut [f32]) {
    // Match the training renderer's center crop, including a dark left margin.
    let width = src.width;
    let left = width.saturating_sub(2 * W) / 2;
    let pad = if width > 2 * W { 3 } else { 0 };
    for (dst, rows) in image
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(src.data.chunks_exact(2 * width))
    {
        let (a, b) = rows.split_at(width);
        let x = left.saturating_sub(pad);
        for ((value, p), q) in dst[pad..]
            .iter_mut()
            .zip(a[x..].as_chunks::<2>().0)
            .zip(b[x..].as_chunks::<2>().0)
        {
            *value = ((p[0] + p[1]) + (q[0] + q[1])) * 0.125 + 0.5;
        }
    }
}

// Keep local strokes at training scale, including both ends of a long line.
// A center crop alone can be entirely inside an account number or a Latin URL.
// The router sees three equally sized windows. The heading model still sees
// the centered crop on which it was trained.
fn survey(src: &Prepared, image: &mut [f32]) {
    const BAND: usize = W / 3;
    let span = src.width - 2 * BAND;
    for (dst, rows) in image
        .as_chunks_mut::<W>()
        .0
        .iter_mut()
        .zip(src.data.chunks_exact(2 * src.width))
    {
        let (a, b) = rows.split_at(src.width);
        for (block, x) in dst
            .as_chunks_mut::<BAND>()
            .0
            .iter_mut()
            .zip([0, span / 2, span])
        {
            for ((value, p), q) in block
                .iter_mut()
                .zip(a[x..].as_chunks::<2>().0)
                .zip(b[x..].as_chunks::<2>().0)
            {
                *value = ((p[0] + p[1]) + (q[0] + q[1])) * 0.125 + 0.5;
            }
        }
    }
}

// Pack the 3x3 neighborhoods in exactly the OHWI order used by the
// classifier. Interior positions copy three consecutive pixels per row.
// Only the two edges need padding, and stride two never reaches the right
// edge of an even-width input. Fixed channel counts let the compiler
// replace short dynamic copies with vector moves.
fn neighborhoods<const H: usize, const W: usize, const C: usize, const STEP: usize>(
    source: &[f32],
    destination: &mut [f32],
) {
    let rows = source.as_chunks::<C>().0.as_chunks::<W>().0;
    let patches = destination
        .as_chunks_mut::<C>()
        .0
        .as_chunks_mut::<3>()
        .0
        .as_chunks_mut::<3>()
        .0;
    let blank = [[0.0; C]; W];
    let area = (H / STEP) * (W / STEP);
    for (image, grid) in rows
        .as_chunks::<H>()
        .0
        .iter()
        .zip(patches.chunks_exact_mut(area))
    {
        for (dy, band) in grid.chunks_exact_mut(W / STEP).enumerate() {
            let y = dy * STEP;
            let a = if y == 0 { &blank } else { &image[y - 1] };
            let b = &image[y];
            let c = image.get(y + 1).unwrap_or(&blank);
            band[0] = [
                [[0.; C], a[0], a[1]],
                [[0.; C], b[0], b[1]],
                [[0.; C], c[0], c[1]],
            ];
            let top = a[STEP - 1..].array_windows::<3>().step_by(STEP);
            let mid = b[STEP - 1..].array_windows::<3>().step_by(STEP);
            let low = c[STEP - 1..].array_windows::<3>().step_by(STEP);
            for (((dst, top), middle), bottom) in band[1..].iter_mut().zip(top).zip(mid).zip(low) {
                *dst = [*top, *middle, *bottom];
            }
            if STEP == 1 {
                band[W - 1] = [
                    [a[W - 2], a[W - 1], [0.; C]],
                    [b[W - 2], b[W - 1], [0.; C]],
                    [c[W - 2], c[W - 1], [0.; C]],
                ];
            }
        }
    }
}

type Gather = fn(&[f32], &mut [f32]);
const SURVEY_STAGES: [(usize, usize, Gather); 4] = [
    (16, 2, neighborhoods::<16, 96, 1, 2>),
    (24, 2, neighborhoods::<8, 48, 16, 2>),
    (32, 2, neighborhoods::<4, 24, 24, 2>),
    (64, 2, neighborhoods::<2, 12, 32, 2>),
];
const STAGES: [(usize, usize, Gather); 5] = [
    (16, 2, neighborhoods::<16, 96, 1, 2>),
    (24, 2, neighborhoods::<8, 48, 16, 2>),
    (32, 1, neighborhoods::<4, 24, 24, 1>),
    (48, 2, neighborhoods::<4, 24, 32, 2>),
    (64, 2, neighborhoods::<2, 12, 48, 2>),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Line,
    Region,
    Survey,
}

fn vote(scores: &[f32]) -> (usize, f32) {
    let best = (1..scores.len()).fold(0, |a, b| if scores[a] >= scores[b] { a } else { b });
    let next = scores
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != best)
        .map(|(_, x)| *x)
        .fold(f32::NEG_INFINITY, f32::max);
    (best, scores[best] - next)
}

#[derive(Clone, Copy)]
pub(crate) struct Transition {
    pub x: usize,
    pub pair: [usize; 2],
}

fn local_vote(cells: &[[f32; 64]], head: &[f32], bias: &[f32]) -> (usize, f32) {
    let mut avg = [0.; 64];
    for cell in cells {
        for (s, x) in avg.iter_mut().zip(cell) {
            *s += x;
        }
    }
    let mut scores = [0.; CLASSES];
    for ((s, b), w) in scores.iter_mut().zip(bias).zip(head.as_chunks::<64>().0) {
        // Four independent accumulators let the compiler vectorize
        // this projection without changing the global route scores.
        let mut lanes = [0.; 4];
        for (p, q) in avg.as_chunks::<4>().0.iter().zip(w.as_chunks::<4>().0) {
            for j in 0..4 {
                lanes[j] += p[j] * q[j];
            }
        }
        *s = b + lanes.into_iter().sum::<f32>() / cells.len() as f32;
    }
    scores[0] += 1.;
    vote(&scores)
}

// Distant ends can contain unrelated scripts even when a long run
// in the middle dominates the vote. A disagreement warrants a contiguous
// projection to locate the transition in the original row.
fn conflict(image: &[f32], head: &[f32], bias: &[f32]) -> bool {
    let cells = image.as_chunks::<64>().0;
    let (a, left) = local_vote(&cells[..2], head, bias);
    let (b, right) = local_vote(&cells[4..], head, bias);
    a != b && left.min(right) >= 1.5 && left.max(right) >= 4.
}

// Each of the six positions before global pooling has a 39-pixel
// receptive field on the half-size crop. Reuse those features to look for
// script changes without applying a convolution at every possible word gap.
fn transition(src: &Prepared, image: &[f32], head: &[f32], bias: &[f32]) -> Option<Transition> {
    if !(80..=560).contains(&src.ink_width) || src.ink_width > src.width {
        return None;
    }
    let cells = image.as_chunks::<64>().0;
    let n = cells.len().min(1 + (src.width + 15) / 32);
    let (a, left) = local_vote(&cells[..n / 2], head, bias);
    let (b, right) = local_vote(&cells[n.div_ceil(2)..n], head, bias);
    if a == b || left.min(right) < 3. || left.max(right) < 8. {
        return None;
    }
    let weights = head.as_chunks::<64>().0;
    // At a true boundary, the running difference between the two
    // projections peaks where the preferred script switches sides.
    let mut at = 0;
    let mut peak = f32::NEG_INFINITY;
    let mut total = 0.;
    let bias = bias[a] - bias[b] + f32::from(a == 0) - f32::from(b == 0);
    for (i, v) in cells[..n - 1].iter().enumerate() {
        total += bias
            + v.iter()
                .zip(weights[a].iter().zip(&weights[b]))
                .map(|(x, (u, w))| x * (u - w))
                .sum::<f32>();
        if total > peak {
            peak = total;
            at = i;
        }
    }
    // Undo the left padding in downsample() and put the transition
    // halfway between the adjacent stride-16 cells of the half-size crop.
    let pad = if src.width > 2 * W { 3 } else { 0 };
    let origin = (src.width.saturating_sub(2 * W) / 2).saturating_sub(pad);
    let x = (origin + 32 * at + 16).saturating_sub(2 * pad + src.left);
    Some(Transition { x, pair: [a, b] })
}

#[derive(Default)]
pub(crate) struct Classifier {
    input: Vec<f32>,
    patches: Vec<f32>,
    output: Vec<f32>,
    transitions: Vec<Option<Transition>>,
    conflicts: Vec<bool>,
}

impl Classifier {
    pub(crate) fn classify(&mut self, regions: &[&Prepared]) -> Vec<usize> {
        self.classify_as(regions, View::Region, |s| vote(&s).0)
    }

    /// Compare the selected reader specifically with the embedded reader.
    /// Two closely matched external scripts alone provide no reason to switch.
    pub(crate) fn primary_margin(&mut self, regions: &[&Prepared]) -> Vec<(usize, f32)> {
        static SURVEY_WEIGHTS: OnceLock<Vec<f32>> = OnceLock::new();
        let primary = |scores: [f32; CLASSES]| {
            let best = vote(&scores).0;
            (best, scores[best] - scores[0])
        };
        // A short label already fits inside the original classifier's
        // receptive area. Preserve its native crop. Consult the faster
        // three-window survey only when the center loses line endings.
        if regions.iter().all(|region| region.width <= 2 * W) {
            return self.classify_as(regions, View::Line, primary);
        }
        let mut routes = vec![(0, 0.); regions.len()];
        let mut direct = Vec::new();
        let mut indices = Vec::new();
        let mut wide = Vec::new();
        let mut sampled = Vec::new();
        for (i, &region) in regions.iter().enumerate() {
            if region.width > 2 * W {
                wide.push(region);
                sampled.push(i);
            } else {
                direct.push(region);
                indices.push((i, true));
            }
        }
        let weights = SURVEY_WEIGHTS.get_or_init(|| read_weights(SURVEY));
        let hints = self.run::<CLASSES, _>(&wide, weights, View::Survey, |mut scores| {
            scores[0] += 1.;
            scores
        });
        for (j, (i, hint)) in sampled.into_iter().zip(hints).enumerate() {
            let (best, margin) = vote(&hint);
            let uncertain = margin < 6.;
            if uncertain || self.conflicts[j] {
                direct.push(regions[i]);
                indices.push((i, uncertain));
            }
            if !uncertain {
                // The compact network's median margin is about half
                // that of the center classifier on the training holdout.
                routes[i] = (best, 2. * (hint[best] - hint[0]));
            }
        }
        // Only a contiguous view can place a word boundary. Scatter
        // the resulting proposals back into the original crop order.
        let votes = self.classify_as(&direct, View::Line, primary);
        let mut cues = vec![None; regions.len()];
        for (j, ((i, uncertain), choice)) in indices.into_iter().zip(votes).enumerate() {
            if uncertain {
                routes[i] = choice;
            }
            cues[i] = self.transitions[j];
        }
        self.transitions = cues;
        routes
    }

    /// The difference of the best and runner-up scores is a routing hint,
    /// not a language probability. Keep both paths on the same weights.
    pub(crate) fn classify_with_margin(&mut self, regions: &[&Prepared]) -> Vec<(usize, f32)> {
        self.classify_as(regions, View::Region, |s| vote(&s))
    }

    pub(crate) fn transition(&self, index: usize) -> Option<Transition> {
        self.transitions.get(index).copied().flatten()
    }

    fn classify_as<T>(
        &mut self,
        regions: &[&Prepared],
        view: View,
        project: impl Fn([f32; CLASSES]) -> T,
    ) -> Vec<T> {
        static READER: OnceLock<Vec<f32>> = OnceLock::new();
        let params = READER.get_or_init(|| read_weights(MODEL));
        self.run::<CLASSES, _>(regions, params, view, |mut scores| {
            // Bare numbers and punctuation occur in all scripts. Prefer the
            // embedded reader when it has comparable evidence.
            scores[0] += 1.0;
            project(scores)
        })
    }

    pub(crate) fn upright(&mut self, regions: &[&Prepared]) -> Vec<f32> {
        static HEADING: OnceLock<Vec<f32>> = OnceLock::new();
        let params = HEADING.get_or_init(|| read_weights(UPRIGHT));
        self.run::<2, _>(regions, params, View::Region, |[down, up]| {
            1. / (1. + (down - up).exp())
        })
    }

    fn run<const N: usize, T>(
        &mut self,
        regions: &[&Prepared],
        weights: &[f32],
        view: View,
        project: impl Fn([f32; N]) -> T,
    ) -> Vec<T> {
        let sketch = view == View::Survey;
        if view == View::Line {
            self.transitions.clear();
        } else if sketch {
            self.conflicts.clear();
        }
        let mut results = Vec::with_capacity(regions.len());
        for rows in regions.chunks(BATCH) {
            self.input.clear();
            self.input.resize(rows.len() * H * W, 0.);
            for (p, image) in rows.iter().zip(self.input.as_chunks_mut::<{ H * W }>().0) {
                if sketch {
                    survey(p, image);
                } else {
                    downsample(p, image);
                }
                if N == 2 {
                    center(image);
                }
            }
            let mut params = weights;
            let (mut h, mut w, mut ci) = (H, W, 1_usize);
            let stages = if sketch {
                &SURVEY_STAGES[..]
            } else {
                &STAGES[..]
            };
            #[cfg(sokol_sme_router)]
            let stages = if sme::route::<N>(weights, &self.input, &mut self.output, sketch) {
                std::mem::swap(&mut self.input, &mut self.output);
                (h, w, ci) = (1, 6, 64);
                params = &weights[weights.len() - 65 * N..];
                &[][..]
            } else {
                stages
            };
            for &(co, stride, gather) in stages {
                let (oh, ow) = (h / stride, w / stride);
                let k = ci * 9;
                let (kernel, tail) = params.split_at(k * co);
                let (bias, tail) = tail.split_at(co);
                params = tail;
                // Every output element, including the zero border, is
                // overwritten. Retain the largest workspace across layers.
                let needed = rows.len() * oh * ow * k;
                if self.patches.len() < needed {
                    self.patches.resize(needed, 0.);
                }
                let patches = &mut self.patches[..needed];
                gather(&self.input, patches);
                self.output.resize(rows.len() * oh * ow * co, 0.);
                matmul(patches, kernel, &mut self.output, k, co, false);
                for values in self.output.chunks_exact_mut(co) {
                    for (v, &b) in values.iter_mut().zip(bias) {
                        *v = (*v + b).max(0.);
                    }
                }
                std::mem::swap(&mut self.input, &mut self.output);
                (h, w, ci) = (oh, ow, co);
            }
            let (head, bias) = params.split_at(64 * N);
            for image in self.input.chunks_exact(h * w * ci) {
                let mut pooled = [0_f32; 64];
                for position in image.chunks_exact(ci) {
                    for (avg, &v) in pooled.iter_mut().zip(position) {
                        *avg += v;
                    }
                }
                for v in &mut pooled {
                    *v /= (h * w) as f32;
                }
                let mut scores = [0_f32; N];
                for (s, (&b, weight)) in scores
                    .iter_mut()
                    .zip(bias.iter().zip(head.chunks_exact(ci)))
                {
                    *s = b + weight.iter().zip(pooled).map(|(x, y)| x * y).sum::<f32>();
                }
                if view == View::Line {
                    let p = regions[results.len()];
                    self.transitions.push(transition(p, image, head, bias));
                } else if sketch {
                    let p = regions[results.len()];
                    self.conflicts
                        .push(p.ink_width <= 560 && conflict(image, head, bias));
                }
                results.push(project(scores));
            }
        }
        results
    }
}
