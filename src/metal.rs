//! Apple GPU inference. The embedded Metal source is compiled by the OS.
//! Each handle owns its command queue, weights, and reusable working buffers.

use std::ffi::{CStr, c_void};
use std::ptr::NonNull;
use std::sync::Mutex;

const SOURCE: &[u8] = include_bytes!("../native/sokol.metal");
const CLASSES: usize = crate::ALPHABET.len();

unsafe extern "C" {
    fn sokol_metal_open(
        data: *const u8,
        length: usize,
        source: *const u8,
        source_size: usize,
        error: *mut u8,
        capacity: usize,
    ) -> *mut c_void;
    fn sokol_metal_close(handle: *mut c_void);
    fn sokol_metal_predict(
        handle: *mut c_void,
        image: *const f32,
        batch: usize,
        width: usize,
        logits: *mut f32,
        error: *mut u8,
        capacity: usize,
    ) -> bool;
}

fn message(error: &[u8]) -> String {
    CStr::from_bytes_until_nul(error)
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

struct Model(NonNull<c_void>);

// SAFETY: Metal resources have no thread affinity. The mutex serializes all
// accesses to the native model, including its shared GPU and CPU buffers.
unsafe impl Send for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: open returned a retained object owned only by this handle.
        unsafe { sokol_metal_close(self.0.as_ptr()) }
    }
}

pub struct Metal {
    model: Mutex<Model>,
}

impl Metal {
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        crate::cpu::validate(data)?;
        let mut error = [0; 2048];
        // SAFETY: open reads both slices synchronously and retains neither.
        let ptr = unsafe {
            sokol_metal_open(
                data.as_ptr(),
                data.len(),
                SOURCE.as_ptr(),
                SOURCE.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let handle = NonNull::new(ptr).ok_or_else(|| message(&error))?;
        Ok(Self {
            model: Mutex::new(Model(handle)),
        })
    }

    /// Convert one contiguous [B,1,32,W] batch in [-1,1] to [B,W/4,CLASSES].
    pub fn predict(
        &self,
        image: &[f32],
        batch: usize,
        width: usize,
        logits: &mut Vec<f32>,
    ) -> Result<(), String> {
        if !(1..=16).contains(&batch)
            || !(4..=1024).contains(&width)
            || !width.is_multiple_of(4)
            || image.len() != batch * 32 * width
        {
            return Err(format!(
                "Invalid Sokol input shape [{batch},1,32,{width}] for {} pixels",
                image.len()
            ));
        }
        let model = self.model.lock().map_err(|_| "Metal model lock poisoned")?;
        logits.resize(batch * (width / 4) * CLASSES, 0.0);
        let mut error = [0; 1024];
        // SAFETY: both slice lengths are checked above. The synchronous native
        // call waits for completion before reading back all logits.
        let ok = unsafe {
            sokol_metal_predict(
                model.0.as_ptr(),
                image.as_ptr(),
                batch,
                width,
                logits.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if !ok {
            logits.clear();
            return Err(message(&error));
        }
        Ok(())
    }
}
