//! Optional PP-OCRv6 scene text detector for macOS. Supply a compatible local
//! Core ML package. The standard Sokol distribution omits this optional model.
//! Keep one [Reader] on a worker thread to reuse the model and its buffers.

use crate::{Compute, Frame, Rect, coreml};
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

unsafe extern "C" {
    fn sokol_scene_detect_open(
        path: *const u8,
        compute: i32,
        side: *mut usize,
        small: *mut bool,
        error: *mut u8,
        length: usize,
    ) -> *mut c_void;
    fn sokol_scene_detect_close(model: *mut c_void);
    fn sokol_scene_detect_predict(
        model: *mut c_void,
        rgba: *const u8,
        width: usize,
        height: usize,
        stride: usize,
        w: usize,
        h: usize,
        side: usize,
        image: *mut f32,
        map: *mut f32,
        error: *mut u8,
        length: usize,
    ) -> bool;
}

fn message(bytes: &[u8]) -> String {
    CStr::from_bytes_until_nul(bytes)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

struct Model(NonNull<c_void>);

// SAFETY: MLModel has no thread affinity. The reader mutex serializes calls.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: the native loader transfers one retain to Model.
        unsafe { sokol_scene_detect_close(self.0.as_ptr()) }
    }
}

struct Workspace {
    model: Model,
    image: Vec<f32>,
    map: Vec<f32>,
}

/// One local, fixed-resolution probability model. The output rectangles cover
/// lines or isolated text, not necessarily single words.
pub struct Reader {
    state: Mutex<Workspace>,
    side: usize,
    small: bool,
}

/// Open the detector in a directory containing `detector.mlpackage`.
pub fn open(directory: &Path) -> Result<Reader, String> {
    Reader::open(directory)
}

impl Reader {
    /// Compile the local detector if needed, allowing all Core ML devices.
    pub fn open(directory: &Path) -> Result<Self, String> {
        Self::open_with_device(directory, Compute::CoreMl)
    }

    /// Select a Core ML compute policy. The portable detector pack is external.
    pub fn open_with_device(directory: &Path, device: Compute) -> Result<Self, String> {
        let units = match device {
            Compute::Auto | Compute::CoreMl => coreml::Compute::All,
            Compute::CoreMlCpu => coreml::Compute::Cpu,
            Compute::CoreMlGpu => coreml::Compute::CpuGpu,
            Compute::CoreMlNeural => coreml::Compute::CpuNeuralEngine,
            _ => return Err("The scene detector requires Core ML".into()),
        };
        let package = directory.join("detector.mlpackage");
        if !package.is_dir() {
            return Err(format!("Missing scene detector: {}", package.display()));
        }
        let path = coreml::c_path(&coreml::compiled_model(&package)?)?;
        let (mut side, mut small, mut error) = (0, false, [0; 1024]);
        // SAFETY: the path and all out parameters live through this call.
        let ptr = unsafe {
            sokol_scene_detect_open(
                path.as_ptr().cast(),
                units as i32,
                &mut side,
                &mut small,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let model =
            Model(NonNull::new(ptr).ok_or_else(|| {
                format!("Cannot load {}: {}", package.display(), message(&error))
            })?);
        if !matches!(side, 960 | 1280 | 1536) {
            return Err("Unsupported detector resolution".into());
        }
        Ok(Self {
            state: Mutex::new(Workspace {
                model,
                image: vec![0.0; 3 * side * side],
                map: vec![0.0; side * side],
            }),
            side,
            small,
        })
    }

    pub fn model(&self) -> &'static str {
        if self.small {
            "PP-OCRv6_small_det"
        } else {
            "PP-OCRv6_tiny_det"
        }
    }

    /// Detect on the entire image. Coordinates refer to the supplied frame,
    /// even when the input is a crop with a larger parent stride.
    pub fn detect(&self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        frame.validate()?;
        let (width, height) = (frame.width as usize, frame.height as usize);
        let longest = width.max(height);
        let used = self.side.min(longest * 2);
        let scaled = |n: usize| ((n * used + longest / 2) / longest).max(1);
        let (w, h) = (scaled(width), scaled(height));
        let mut state = self
            .state
            .lock()
            .map_err(|_| "Scene detector lock poisoned")?;
        let mut error = [0; 1024];
        // SAFETY: frame.validate checked the borrowed RGBA extent. Both model
        // buffers have the fixed lengths negotiated at load and w,h <= side.
        let ok = unsafe {
            sokol_scene_detect_predict(
                state.model.0.as_ptr(),
                frame.pixels.as_ptr(),
                width,
                height,
                frame.stride,
                w,
                h,
                self.side,
                state.image.as_mut_ptr(),
                state.map.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !ok {
            return Err(format!("Scene detection failed: {}", message(&error)));
        }
        let threshold = if self.small { 0.45 } else { 0.4 };
        regions(&mut state.map, self.side, w, h, frame.bounds(), threshold)
    }
}

// The DB head predicts the inner part of each text region. Use 8-connected
// components so thin diagonal strokes stay together without bridging spaces.
const MASK: f32 = 0.2;
const UNCLIP: f32 = 1.4;
const MAX_REGIONS: usize = 3000;

// Scoring a slanted strip against its axis-aligned box penalizes it for
// two triangles of background. Measure the box along its principal axis
// when the axis-aligned fit is loose. Only the returned crop is horizontal.
fn fitted_size(points: &[(u16, u16)], w: f32, h: f32) -> (f32, f32) {
    if points.len() as f32 >= 0.8 * w * h {
        return (w, h);
    }
    let (mut sx, mut sy, mut xx, mut xy, mut yy) = (0., 0., 0., 0., 0.);
    for &(x, y) in points {
        let (x, y) = (f64::from(x), f64::from(y));
        sx += x;
        sy += y;
        xx += x * x;
        xy += x * y;
        yy += y * y;
    }
    let n = points.len() as f64;
    let angle = (2. * (xy * n - sx * sy)).atan2((xx - yy) * n - sx * sx + sy * sy) * 0.5;
    let (s, c) = (angle as f32).sin_cos();
    let (mut left, mut top) = (f32::INFINITY, f32::INFINITY);
    let (mut right, mut bottom) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &(x, y) in points {
        let (x, y) = (f32::from(x), f32::from(y));
        let (u, v) = (c * x + s * y, c * y - s * x);
        left = left.min(u);
        top = top.min(v);
        right = right.max(u);
        bottom = bottom.max(v);
    }
    let pixel = s.abs() + c.abs();
    let size = (right - left + pixel, bottom - top + pixel);
    if size.0 * size.1 < w * h {
        size
    } else {
        (w, h)
    }
}

fn regions(
    map: &mut [f32],
    stride: usize,
    w: usize,
    h: usize,
    frame: Rect,
    threshold: f32,
) -> Result<Vec<Rect>, String> {
    let mut boxes = Vec::new();
    let mut points = Vec::new();
    let mut total_area = 0;
    for y in 0..h {
        for x in 0..w {
            let at = y * stride + x;
            if !map[at].is_finite() {
                return Err("Nonfinite detector probability".into());
            }
            if map[at] <= MASK {
                continue;
            }

            let (mut left, mut top, mut right, mut bottom) = (x, y, x, y);
            let mut mass = std::mem::take(&mut map[at]);
            // The largest supported model side is 1536. A compact coordinate
            // queue also retains the component for estimating its direction.
            points.clear();
            points.push((x as u16, y as u16));
            let mut cursor = 0;
            while cursor < points.len() {
                let (u, v) = points[cursor];
                let (u, v) = (usize::from(u), usize::from(v));
                cursor += 1;
                left = left.min(u);
                top = top.min(v);
                right = right.max(u);
                bottom = bottom.max(v);
                for row in v.saturating_sub(1)..(v + 2).min(h) {
                    let first = u.saturating_sub(1);
                    let begin = row * stride + first;
                    let end = row * stride + (u + 2).min(w);
                    for (offset, p) in map[begin..end].iter_mut().enumerate() {
                        if *p > MASK {
                            mass += std::mem::take(p);
                            points.push(((first + offset) as u16, row as u16));
                        }
                    }
                }
            }

            if !mass.is_finite() {
                return Err("Nonfinite detector component".into());
            }
            if right - left < 2 || bottom - top < 2 {
                continue;
            }
            let (bw, bh) = fitted_size(
                &points,
                (right + 1 - left) as f32,
                (bottom + 1 - top) as f32,
            );
            if bw.min(bh) < 3.0 || mass < threshold * bw * bh {
                continue;
            }
            // DB expands by the fitted area divided by its perimeter.
            let pad = UNCLIP * bw * bh / (2.0 * (bw + bh));
            let bounds = |start: usize, last: usize, size: usize, original: u32| {
                let ratio = original as f32 / size as f32;
                let lo = ((start as f32 - pad) * ratio).floor() as u32;
                let hi = (((last + 1) as f32 + pad) * ratio).ceil() as u32;
                (lo, hi.min(original) - lo)
            };
            let (x, width) = bounds(left, right, w, frame.width);
            let (y, height) = bounds(top, bottom, h, frame.height);
            let rect = Rect::new(x, y, width, height);
            total_area += rect.area();
            if boxes.len() >= MAX_REGIONS || total_area > frame.area() * 4 {
                return Err("Too many overlapping text regions. Read a smaller area.".into());
            }
            boxes.push(rect);
        }
    }

    crate::incremental::sort_reading_order(&mut boxes, |r| *r);
    Ok(boxes)
}
