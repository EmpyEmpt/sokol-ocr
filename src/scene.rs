//! Optional English scene-word recognition with PARSeq Tiny on macOS.
//!
//! Each rectangle must contain **one word** of 1–25 printable ASCII characters.
//! There is no detector or background class. On a blank or a multi-word crop
//! the network may invent a plausible word. Use another reader for full pages.
//! Supply a compatible local `parseq-tiny.mlpackage` and open it once on a
//! worker thread. The standard Sokol distribution omits this optional model.

use crate::{Compute, Frame, Line, Options, Profile, Rect, Word, coreml, engine::MAX_LINES};
use std::{path::Path, sync::Mutex, time::Instant};

const H: usize = 32;
const W: usize = 128;
const PIXELS: usize = H * W;
const STEPS: usize = 26;
const SYMBOLS: &[u8; 94] = include_bytes!(concat!(env!("OUT_DIR"), "/scene-symbols.bin"));
const CLASSES: usize = 1 + SYMBOLS.len();
const ALPHABET: &[u8] = include_bytes!("../tools/scene/alphabet.json");

// Vertical stacking lets the model share the native bridge without copying
// RGB data or converting scene backgrounds to a binary text mask.
type Network = coreml::Model<{ 3 * H }, CLASSES>;

/// Reusable single-word recognizer. Use [Reader::regions_profile] for multiple crops.
pub struct Reader {
    model: Mutex<Network>,
    device: Compute,
}

impl Reader {
    /// Open a directory containing parseq-tiny.mlpackage.
    pub fn open(directory: &Path) -> Result<Self, String> {
        Self::open_with_device(directory, Compute::CoreMl)
    }

    pub fn open_with_device(directory: &Path, device: Compute) -> Result<Self, String> {
        let (device, units) = match device {
            Compute::Auto | Compute::CoreMl => (Compute::CoreMl, coreml::Compute::All),
            Compute::CoreMlCpu => (device, coreml::Compute::Cpu),
            Compute::CoreMlGpu => (device, coreml::Compute::CpuGpu),
            Compute::CoreMlNeural => (device, coreml::Compute::CpuNeuralEngine),
            _ => return Err("The English scene reader requires Core ML".into()),
        };
        let source = directory.join("parseq-tiny.mlpackage");
        if !source.is_dir() {
            return Err(format!("Missing scene word package: {}", source.display()));
        }
        let compiled = coreml::compiled_model(&source)?;
        let model = Network::open(&coreml::c_path(&compiled)?, units, ALPHABET)?;
        Ok(Self {
            model: Mutex::new(model),
            device,
        })
    }

    pub fn model(&self) -> &'static str {
        "parseq-tiny"
    }
    pub fn language(&self) -> &'static str {
        "en"
    }

    pub fn recognize(&self, frame: Frame<'_>, options: Options) -> Result<Vec<Line>, String> {
        self.profile(frame, options).map(|p| p.0)
    }

    /// The whole frame is one tightly cropped word. Line and literal options
    /// are implicit. No script corrections or whitespace inference are applied.
    pub fn profile(
        &self,
        frame: Frame<'_>,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.region_profile(frame, frame.bounds(), options)
    }

    pub fn region_profile(
        &self,
        frame: Frame<'_>,
        rect: Rect,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.regions_profile(frame, &[rect], options)
    }

    /// Preserve the order and original bounds of submitted word crops.
    /// Empty or unterminated predictions are omitted and counted as rejected.
    pub fn regions_profile(
        &self,
        frame: Frame<'_>,
        rects: &[Rect],
        _options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        let start = Instant::now();
        frame.validate()?;
        if rects.len() > MAX_LINES
            || rects.iter().any(|r| frame.crop(*r).is_none())
            || rects.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
        {
            return Err("Invalid or excessive scene word regions".into());
        }
        let mut stats = Profile {
            device: self.device,
            candidates: rects.len(),
            windows: rects.len(),
            ..Profile::default()
        };
        let mut lines = Vec::with_capacity(rects.len());
        let mut pixels = vec![0.0; 3 * PIXELS];
        let mut logits = Vec::new();
        for &rect in rects {
            let before = Instant::now();
            resize(frame.crop(rect).unwrap(), &mut pixels);
            stats.prepare_us += before.elapsed().as_micros() as u64;
            let before = Instant::now();
            self.model
                .lock()
                .map_err(|_| "Scene model lock poisoned")?
                .predict(&pixels, 1, W, STEPS, &mut logits)?;
            stats.predict_us += before.elapsed().as_micros() as u64;
            stats.batches += 1;
            let before = Instant::now();
            if let Some(line) = decode(&logits, rect)? {
                lines.push(line);
            }
            stats.decode_us += before.elapsed().as_micros() as u64;
        }
        stats.rejected = rects.len() - lines.len();
        stats.total_us = start.elapsed().as_micros() as u64;
        Ok((lines, stats))
    }
}

// Keys cubic filter with a wider footprint for reduction. This matches the
// antialiased RGB input used by the training pipeline on larger word crops.
fn taps(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f32 / dst as f32;
    let radius = scale.max(1.);
    (0..dst)
        .map(|i| {
            let center = (i as f32 + 0.5) * scale - 0.5;
            let start = (center - 2. * radius).ceil().max(0.) as usize;
            let end = ((center + 2. * radius).ceil() as usize).min(src);
            let mut weights = (start..end)
                .map(|j| {
                    let x = (center - j as f32).abs() / radius;
                    if x < 1. {
                        1. + x * x * (1.5 * x - 2.5)
                    } else {
                        -0.5 * (x - 1.) * (x - 2.) * (x - 2.)
                    }
                })
                .collect::<Vec<_>>();
            let sum: f32 = weights.iter().sum();
            for v in &mut weights {
                *v /= sum;
            }
            (start, weights)
        })
        .collect()
}

fn resize(frame: Frame<'_>, dst: &mut [f32]) {
    let width = frame.width as usize;
    let xs = taps(width, W);
    let mut row = vec![[0.; 3]; width];
    for (y, (top, weights)) in taps(frame.height as usize, H).into_iter().enumerate() {
        row.fill([0.; 3]);
        for (dy, weight) in weights.into_iter().enumerate() {
            let offset = (top + dy) * frame.stride;
            let pixels = &frame.pixels[offset..offset + 4 * width];
            for (rgb, pixel) in row.iter_mut().zip(pixels.as_chunks::<4>().0) {
                for c in 0..3 {
                    rgb[c] += weight * pixel[c] as f32;
                }
            }
        }
        for (x, (left, weights)) in xs.iter().enumerate() {
            let mut rgb = [0.; 3];
            for (pixel, &weight) in row[*left..].iter().zip(weights) {
                for c in 0..3 {
                    rgb[c] += weight * pixel[c];
                }
            }
            for c in 0..3 {
                dst[c * PIXELS + y * W + x] = rgb[c].clamp(0., 255.) * (2. / 255.) - 1.;
            }
        }
    }
}

fn decode(logits: &[f32], rect: Rect) -> Result<Option<Line>, String> {
    let mut text = String::new();
    let mut log_sum = 0.;
    let mut weakest = 1.0_f32;
    for row in logits.as_chunks::<CLASSES>().0 {
        if row.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite scene word logits".into());
        }
        let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let class = row.iter().position(|&x| x == best).unwrap();
        // The first control token is EOS. Unlike CTC, repeated letters
        // occupy distinct positions and must be preserved.
        if class == 0 {
            if text.is_empty() {
                return Ok(None);
            }
            let confidence = (log_sum / text.len() as f32).exp();
            let word = Word {
                text: text.clone(),
                rect,
                confidence,
            };
            return Ok(Some(Line {
                text,
                rect,
                confidence,
                weakest,
                words: vec![word],
            }));
        }
        let p = row.iter().map(|&x| (x - best).exp()).sum::<f32>().recip();
        log_sum += p.ln();
        weakest = weakest.min(p);
        text.push(SYMBOLS[class - 1] as char);
    }
    Ok(None)
}
