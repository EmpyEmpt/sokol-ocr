//! Optional local document-line detector. Keep one reader per worker to
//! reuse its Core ML model and fixed-resolution input and output buffers.
//! Use a complete page or screen. Each input is scaled to the full canvas,
//! so small incremental patches lose context and inflate glyphs beyond the
//! training scale. Use the default geometric detector for those updates.

mod boxes;
mod fusion;
mod raster;
mod refine;

use crate::{Compute, Frame, Rect, coreml};
use raster::Canvas;
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Mutex;

unsafe extern "C" {
    fn sokol_dense_open(
        path: *const u8,
        compute: i32,
        side: *mut usize,
        error: *mut u8,
        length: usize,
    ) -> *mut c_void;
    fn sokol_dense_close(model: *mut c_void);
    fn sokol_dense_predict(
        model: *mut c_void,
        image: *mut f32,
        maps: *mut f32,
        side: usize,
        error: *mut u8,
        length: usize,
    ) -> bool;
}

fn message(buf: &[u8]) -> String {
    CStr::from_bytes_until_nul(buf)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

struct Model(NonNull<c_void>);

// SAFETY: MLModel has no thread affinity. The reader mutex serializes calls.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: open transferred one retain to Model.
        unsafe { sokol_dense_close(self.0.as_ptr()) }
    }
}

struct Workspace {
    model: Model,
    image: Vec<f32>,
    maps: Vec<f32>,
}

/// Bounds in original image pixels and a relative center-map score.
/// Confidence is for detection only, separate from recognition confidence.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Detection {
    pub rect: Rect,
    pub confidence: f32,
}

struct Proposals {
    lines: Vec<Detection>,
    geometry: Option<Vec<Rect>>,
    weak: Vec<Detection>,
}

/// A reusable local, fixed-resolution grayscale line detector.
pub struct Reader {
    state: Mutex<Workspace>,
    side: usize,
}

impl Reader {
    /// Open a line-core-v1 .mlpackage or .mlmodelc using any Core ML device.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_device(path, Compute::CoreMl)
    }

    /// The detector runs on Core ML independently of the recognition network.
    pub fn open_with_device(path: &Path, device: Compute) -> Result<Self, String> {
        let units = match device {
            Compute::Auto | Compute::CoreMl => coreml::Compute::All,
            Compute::CoreMlCpu | Compute::Cpu => coreml::Compute::Cpu,
            Compute::CoreMlGpu | Compute::Metal => coreml::Compute::CpuGpu,
            Compute::CoreMlNeural => coreml::Compute::CpuNeuralEngine,
        };
        let compiled = match path.extension().and_then(|v| v.to_str()) {
            Some("mlpackage") => coreml::compiled_model(path)?,
            Some("mlmodelc") => path.to_path_buf(),
            _ => return Err("Expected a dense .mlpackage or .mlmodelc".into()),
        };
        let native = coreml::c_path(&compiled)?;
        let (mut side, mut error) = (0, [0; 1024]);
        // SAFETY: CString and both out parameters live through this call.
        let ptr = unsafe {
            sokol_dense_open(
                native.as_ptr().cast(),
                units as i32,
                &mut side,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let model = Model(
            NonNull::new(ptr)
                .ok_or_else(|| format!("Cannot load {}: {}", path.display(), message(&error)))?,
        );
        if !matches!(side, 1024 | 1536) {
            return Err("Unsupported document line resolution".into());
        }
        Ok(Self {
            state: Mutex::new(Workspace {
                model,
                image: vec![1.0; side * side],
                maps: vec![0.0; side * side / 4],
            }),
            side,
        })
    }

    /// Detect horizontal text on one strided RGBA image or subframe.
    pub fn lines(&self, frame: Frame<'_>) -> Result<Vec<Detection>, String> {
        frame.validate()?;
        self.predict(frame, || Ok(None)).map(|p| p.lines)
    }

    fn predict(
        &self,
        frame: Frame<'_>,
        get_geometry: impl FnOnce() -> Result<Option<Vec<Rect>>, String>,
    ) -> Result<Proposals, String> {
        let mut state = self.state.lock().map_err(|_| "Detector lock poisoned")?;
        let canvas = Canvas::fit(frame, self.side);
        canvas.render(frame, &mut state.image);
        let mut error = [0; 1024];
        // SAFETY: the model shape is validated at open. The exclusively
        // borrowed buffers cover image[1,1,n,n] and maps[1,4,n/4,n/4].
        let ok = unsafe {
            sokol_dense_predict(
                state.model.0.as_ptr(),
                state.image.as_mut_ptr(),
                state.maps.as_mut_ptr(),
                self.side,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !ok {
            return Err(message(&error));
        }
        // Reject non-finite output before thresholding can silently drop text.
        let peak = state
            .maps
            .iter()
            .fold(0_u32, |max, v| max.max(v.to_bits() & 0x7fff_ffff));
        if peak >= f32::INFINITY.to_bits() {
            return Err("Non-finite Core ML detector output".into());
        }
        let mut lines = boxes::lines(&canvas, &state.maps)?;
        let geometry = get_geometry()?;
        let weak = geometry
            .as_deref()
            .unwrap_or_default()
            .iter()
            .copied()
            .filter(|r| r.height >= 5 && r.width <= 2 * r.height)
            .map(|rect| Detection {
                rect,
                confidence: canvas.response(rect, &state.maps),
            })
            .filter(|d| d.confidence >= 0.001)
            .collect();
        drop(state);
        let budget = frame.bounds().area() * 4;
        if lines.iter().map(|d| d.rect.area()).sum::<u64>() > budget {
            return Err("Excessive dense line area".into());
        }
        lines.retain(|d| !refine::tiled(frame, d.rect));
        for line in &mut lines {
            line.rect = refine::align(frame, line.rect);
        }
        Ok(Proposals {
            lines,
            weak,
            geometry,
        })
    }

    /// Pass these rectangles unchanged to [crate::Engine::regions_profile].
    pub fn detect(&self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        Ok(self.lines(frame)?.into_iter().map(|d| d.rect).collect())
    }

    /// Confirm weak regions, reunite split text and recover compact labels
    /// in repeated rows or columns using original-scale geometry.
    pub fn mixed(&self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        self.mixed_with_status(frame).map(|p| p.0)
    }

    /// The boolean indicates whether source geometry contributed to the
    /// detection pass. On the edge-fragment limit only, return the complete
    /// learned detection and report false. All other errors are preserved.
    pub fn mixed_with_status(&self, frame: Frame<'_>) -> Result<(Vec<Rect>, bool), String> {
        frame.validate()?;
        // Original-scale components and the learned detector share only
        // immutable pixels. For a full page, let Core ML and the CPU work
        // concurrently. If no thread is available, compute the same layout
        // synchronously before using the response maps.
        let Proposals {
            lines,
            geometry,
            weak,
        } = std::thread::scope(|scope| {
            let helper = if frame.bounds().area() >= 512 * 1024 {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || crate::detect(frame))
                    .ok()
            } else {
                None
            };
            self.predict(frame, || {
                let found = match helper {
                    Some(job) => job.join().map_err(|_| "Geometry worker panicked")?,
                    None => crate::detect(frame),
                };
                match found {
                    Ok(rects) => Ok(Some(rects)),
                    Err(error) if error == crate::layout::TOO_COMPLEX => Ok(None),
                    Err(error) => Err(error),
                }
            })
        })?;
        let Some(geometric) = geometry else {
            return Ok((lines.into_iter().map(|d| d.rect).collect(), false));
        };
        let rects = fusion::mix(&lines, &geometric, &weak);
        if rects.len() > crate::engine::MAX_LINES
            || rects.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
        {
            return Err("Excessive mixed line proposals".into());
        }
        Ok((rects, true))
    }
}
