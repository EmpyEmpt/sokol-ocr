//! Optional whole-document quarter turns. Find text bands in both page
//! directions, infer their common heading, and rotate the page only once.
//! Ordinary screenshots never take this path.
use crate::{Frame, Rect};

pub(crate) struct Turn {
    data: Vec<u8>,
    width: u32,
    height: u32,
    // Clockwise quarter turns applied to the source to get the upright view.
    clockwise: u8,
}

impl Turn {
    #[cfg(not(target_os = "macos"))]
    pub(crate) fn estimate(_: Frame<'_>) -> Option<Self> {
        None
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn estimate(frame: Frame<'_>) -> Option<Self> {
        if frame.width.min(frame.height) < 160 || frame.bounds().area() > 16 * 1024 * 1024 {
            return None;
        }
        let clockwise = heading::estimate(frame)?;
        let w = frame.width as usize;
        let h = frame.height as usize;
        let (width, height) = if clockwise == 2 { (w, h) } else { (h, w) };
        let mut data = vec![0u8; width * height * 4];
        let dst = data.as_chunks_mut::<4>().0;
        // A short strip of rows keeps the transpose inside cache. Read only
        // the visible bytes of the source, including for strided subframes.
        for start in (0..h).step_by(32) {
            for y in start..(start + 32).min(h) {
                let i = y * frame.stride;
                let src = frame.pixels[i..i + 4 * w].as_chunks::<4>().0;
                match clockwise {
                    1 => {
                        for (x, &p) in src.iter().enumerate() {
                            dst[x * h + h - 1 - y] = p;
                        }
                    }
                    2 => {
                        let j = (h - 1 - y) * w;
                        for (q, p) in dst[j..j + w].iter_mut().zip(src.iter().rev()) {
                            *q = *p;
                        }
                    }
                    _ => {
                        for (x, &p) in src.iter().enumerate() {
                            dst[(w - 1 - x) * h + y] = p;
                        }
                    }
                }
            }
        }
        Some(Self {
            data,
            width: width as u32,
            height: height as u32,
            clockwise,
        })
    }

    pub(crate) fn view(&self) -> Result<Frame<'_>, String> {
        Frame::new(&self.data, self.width, self.height, self.width as usize * 4)
    }

    // A subsequent warp now owns the raster. Keep only the geometry
    // needed by original() to project the final detections.
    pub(crate) fn release_pixels(&mut self) {
        self.data = Vec::new();
    }

    // Use exclusive right and bottom edges to invert exactly, including
    // crops that touch the boundary.
    pub(crate) fn original(&self, r: Rect) -> Rect {
        match self.clockwise {
            1 => Rect::new(r.y, self.width.saturating_sub(r.right()), r.height, r.width),
            2 => Rect::new(
                self.width.saturating_sub(r.right()),
                self.height.saturating_sub(r.bottom()),
                r.width,
                r.height,
            ),
            _ => Rect::new(
                self.height.saturating_sub(r.bottom()),
                r.x,
                r.height,
                r.width,
            ),
        }
    }
}

#[cfg(target_os = "macos")]
mod heading {
    use crate::{
        Frame, Rect,
        preprocess::{self, Prepared},
        script_router::Classifier,
    };

    struct Band {
        score: usize,
        rect: Rect,
    }

    // Work in the tentative page's coordinates. The second probe reads
    // columns as rows so the source never needs to be transposed to check.
    fn inspect(frame: Frame<'_>, swapped: bool, quick: bool) -> (usize, Vec<Band>) {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let (width, height) = if swapped { (h, w) } else { (w, h) };
        let length = (width / 5).clamp(128, 192);
        let samples = 32;
        let stride = length / samples;
        let mut bands = Vec::new();
        let mut total = 0;
        let lane = (width - length) / 4;
        let mut n = (height - 1) / 2;
        if quick {
            n = n.min(384);
        }
        let offset = if quick { (height - 1 - 2 * n) / 3 } else { 0 };
        let mut profile = vec![0u8; n];
        for i in 0..if quick { 1 } else { 4 } {
            let start = if quick { lane } else { (2 * i + 1) * lane / 2 };
            let point = |k: usize| {
                let v = frame.pixels[k + 1];
                u8::from(
                    v.abs_diff(frame.pixels[k + 5])
                        .max(v.abs_diff(frame.pixels[k + frame.stride + 1]))
                        >= 22,
                )
            };
            // In either direction, touch neighboring columns together.
            // A stride-sized inner step would repeatedly evict whole rows.
            if swapped {
                profile.fill(0);
                for i in 0..samples {
                    let k = (start + i * stride) * frame.stride + 4 * (w - 2 - offset);
                    for (j, mass) in profile.iter_mut().enumerate() {
                        *mass += point(k - 8 * j);
                    }
                }
            } else {
                for (j, mass) in profile.iter_mut().enumerate() {
                    let k = (offset + 1 + 2 * j) * frame.stride + start * 4;
                    *mass = (0..samples).map(|i| point(k + i * 4 * stride)).sum();
                }
            }
            let mut begin = 0;
            let mut end = 0;
            let mut mass = 0;
            let mut peak = 0;
            for (j, &level) in profile.iter().enumerate() {
                let y = offset + 1 + 2 * j;
                let ink = level as usize;
                if ink >= 2 {
                    if mass == 0 {
                        begin = y;
                    }
                    mass += ink;
                    peak = peak.max(ink);
                    end = y;
                } else if mass > 0 {
                    let size = end - begin + 2;
                    if (8..=56).contains(&size) && peak >= 5 && mass >= size * 2 {
                        let score = mass * 1024 / (size + 5);
                        let rect = Rect::new(
                            start as u32,
                            begin.saturating_sub(2) as u32,
                            (samples * stride) as u32,
                            (size + 4).min(height - begin + 1) as u32,
                        );
                        bands.push(Band { score, rect });
                        total += mass.min(size * 8);
                    }
                    mass = 0;
                    peak = 0;
                }
            }
        }
        (total, bands)
    }

    fn strip(frame: Frame<'_>, swapped: bool, rect: Rect) -> Option<Prepared> {
        if !swapped {
            return preprocess::prepare_parts(frame, rect, false)
                .into_iter()
                .next();
        }
        let w = rect.width as usize;
        let h = rect.height as usize;
        let mut data = vec![0u8; w * h * 4];
        for y in 0..h {
            let sx = frame.width as usize - rect.y as usize - y - 1;
            for x in 0..w {
                let from = (rect.x as usize + x) * frame.stride + sx * 4;
                let to = (y * w + x) * 4;
                data[to..to + 4].copy_from_slice(&frame.pixels[from..from + 4]);
            }
        }
        let view = Frame::new(&data, rect.width, rect.height, w * 4).ok()?;
        preprocess::prepare_parts(view, view.bounds(), false)
            .into_iter()
            .next()
    }

    fn examples(
        frame: Frame<'_>,
        swapped: bool,
        mut bands: Vec<Band>,
        count: usize,
    ) -> Vec<Prepared> {
        bands.sort_unstable_by_key(|r| std::cmp::Reverse(r.score));
        let mut spans = Vec::<Rect>::new();
        let mut prepared = Vec::new();
        for probe in bands.iter().take(32) {
            let r = probe.rect;
            if spans.iter().any(|&old| r.intersection(old).is_some()) {
                continue;
            }
            if let Some(p) = strip(frame, swapped, r)
                && p.ink_width >= 110
            {
                prepared.push(p);
                spans.push(r);
                if prepared.len() == count {
                    break;
                }
            }
        }
        prepared
    }

    // Compare the same pixels in opposite directions. A decisive agreement
    // needs just one batch when there is no competing page axis.
    fn support(
        frame: Frame<'_>,
        swapped: bool,
        bands: Vec<Band>,
        compare: bool,
        classifier: &mut Classifier,
    ) -> f32 {
        let mut prepared = examples(frame, swapped, bands, 8);
        if prepared.len() < 4 {
            return 0.;
        }
        let mut predict = |data: &[Prepared]| classifier.upright(&data.iter().collect::<Vec<_>>());
        let up = predict(&prepared);
        if !compare && up.iter().filter(|&&p| p > 0.85).count() * 4 >= up.len() * 3 {
            return 1.;
        }
        for p in &mut prepared {
            p.data.reverse();
        }
        let down = predict(&prepared);
        up.iter().zip(&down).map(|(p, q)| p - q).sum::<f32>() / up.len() as f32
    }

    pub(super) fn estimate(frame: Frame<'_>) -> Option<u8> {
        let mut classifier = Classifier::default();
        // A regular upright page only needs a small local probe. This
        // shortcut can never rotate the page on its own.
        let (strength, local) = inspect(frame, false, true);
        if local.len() >= 6 && strength * 4 > inspect(frame, true, true).0 * 5 {
            let chips = examples(frame, false, local, 4);
            if chips.len() == 4 {
                let votes = classifier.upright(&chips.iter().collect::<Vec<_>>());
                if votes.iter().filter(|&&p| p > 0.85).count() >= 3
                    && votes.iter().all(|&p| p > 0.20)
                {
                    return None;
                }
            }
        }
        let (a, h) = inspect(frame, false, false);
        let (b, v) = inspect(frame, true, false);
        let (swapped, vote) = if a.max(b) * 2 < a.min(b) * 3 {
            // A grid can have pronounced gutters in both directions. Use
            // the stronger absolute heading margin only if it is distinct.
            let x = support(frame, false, h, true, &mut classifier);
            let y = support(frame, true, v, true, &mut classifier);
            if (x.abs() - y.abs()).abs() < 0.20 {
                return None;
            }
            if x.abs() > y.abs() {
                (false, x)
            } else {
                (true, y)
            }
        } else if b > a {
            (true, support(frame, true, v, false, &mut classifier))
        } else {
            (false, support(frame, false, h, false, &mut classifier))
        };
        if vote > 0.4 {
            swapped.then_some(3)
        } else if vote < -0.4 {
            Some(if swapped { 1 } else { 2 })
        } else {
            None
        }
    }
}
