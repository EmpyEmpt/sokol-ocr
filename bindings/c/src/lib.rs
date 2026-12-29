//! Versioned synchronous C ABI. See include/SokolC.h for the ownership contract.

use serde::Serialize;
use sokol_ocr::language::{self, Detection};
use sokol_ocr::{Compute, Engine, Frame, Incremental, Line, Options, UpdateStats};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::null_mut;
use std::sync::Mutex;

const LINE: u32 = 1;
const LITERAL: u32 = 2;
const INCREMENTAL: u32 = 4;
const ANGLES: u32 = 8;

fn compute(value: u32) -> Result<Compute, String> {
    Ok(match value {
        0 => Compute::Auto,
        1 => Compute::Cpu,
        2 => Compute::Metal,
        3 => Compute::CoreMl,
        4 => Compute::CoreMlCpu,
        5 => Compute::CoreMlGpu,
        6 => Compute::CoreMlNeural,
        _ => return Err(format!("Unknown Sokol backend {value}")),
    })
}

/// Opaque to the caller. A panic poisons the session instead of exposing a
/// partially updated cache to the next call.
pub struct SokolEngine(Mutex<Session>);

struct Session {
    engine: Engine,
    cache: Incremental,
    options: Options,
    last_device: Compute,
}

#[derive(Serialize)]
struct LanguageTag {
    language: &'static str,
    script: &'static str,
    language_confidence: f32,
    language_ambiguous: bool,
}

impl From<Detection> for LanguageTag {
    fn from(tag: Detection) -> Self {
        Self {
            language: tag.language,
            script: tag.script,
            language_confidence: tag.confidence,
            language_ambiguous: tag.ambiguous,
        }
    }
}

#[derive(Serialize)]
struct TaggedLine<'a> {
    #[serde(flatten)]
    line: &'a Line,
    #[serde(flatten)]
    tag: LanguageTag,
}

#[derive(Serialize)]
struct Output<'a> {
    width: u32,
    height: u32,
    backend: Compute,
    angles: bool,
    #[serde(flatten)]
    tag: LanguageTag,
    lines: Vec<TaggedLine<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    update: Option<UpdateStats>,
}

impl Session {
    fn recognize(&mut self, frame: Frame<'_>, flags: u32) -> Result<CString, String> {
        if flags & !(LINE | LITERAL | INCREMENTAL | ANGLES) != 0 {
            return Err("Unknown Sokol recognition flags".into());
        }
        let options = Options {
            line: flags & LINE != 0,
            literal: flags & LITERAL != 0,
        };
        let incremental = flags & INCREMENTAL != 0;
        let angles = flags & ANGLES != 0;
        if angles && (options.line || incremental) {
            return Err("Angle search requires a full, non-incremental image".into());
        }
        if !incremental || self.options != options {
            self.cache.reset();
        }
        self.options = options;
        let owned;
        let (lines, update) = if incremental {
            // Auto can switch device between requests. Track the actual last
            // pass, retaining its identity across cache hits.
            let mut device = self.last_device;
            let read = |source: Frame<'_>, roi| -> Result<Vec<Line>, String> {
                let (lines, profile) = self.engine.region_profile(source, roi, options)?;
                device = profile.device;
                Ok(lines)
            };
            let result = if options.line {
                self.cache.update_line(frame, read)?
            } else {
                self.cache.update(frame, read)?
            };
            self.last_device = device;
            (result.lines, Some(result.stats))
        } else {
            let (lines, profile) = self.engine.profile_with_angles(frame, options, angles)?;
            self.last_device = profile.device;
            owned = lines;
            (owned.as_slice(), None)
        };
        // Even a reused line can acquire new language context from its neighbors.
        let tags = language::detect_layout(lines);
        let json = serde_json::to_vec(&Output {
            width: frame.width,
            height: frame.height,
            backend: self.last_device,
            angles,
            tag: tags.page.into(),
            lines: lines
                .iter()
                .zip(tags.lines)
                .map(|(line, tag)| TaggedLine {
                    line,
                    tag: tag.into(),
                })
                .collect(),
            update,
        })
        .map_err(|e| e.to_string())?;
        CString::new(json).map_err(|_| "NUL in Sokol JSON response".into())
    }
}

// The only unwinding boundary. No reference into an engine or caller buffer
// escapes a call. Even a failed operation returns an independently owned error.
unsafe fn boundary<T>(
    error: *mut *mut c_char,
    failure: T,
    run: impl FnOnce() -> Result<T, String>,
) -> T {
    let result = catch_unwind(AssertUnwindSafe(run))
        .unwrap_or_else(|_| Err("Internal Sokol panic. Recreate the engine.".into()));
    if !error.is_null() {
        let message = match &result {
            Ok(_) => null_mut(),
            Err(text) => CString::new(text.as_bytes())
                .unwrap_or_else(|_| c"Invalid Sokol error message".to_owned())
                .into_raw(),
        };
        // SAFETY: Each exported function requires a writable error slot or NULL.
        unsafe { error.write(message) };
    }
    result.unwrap_or(failure)
}

fn with_session<T>(
    engine: Option<&SokolEngine>,
    run: impl FnOnce(&mut Session) -> Result<T, String>,
) -> Result<T, String> {
    let mut session = engine
        .ok_or("Missing Sokol engine")?
        .0
        .lock()
        .map_err(|_| "Sokol session interrupted. Recreate the engine.")?;
    run(&mut session)
}

fn create(backend: u32, directory: Option<&str>) -> Result<*mut SokolEngine, String> {
    let engine = Engine::embedded(compute(backend)?)?;
    #[cfg(target_os = "macos")]
    let engine = match directory {
        Some(path) => engine.with_language_packs(std::path::Path::new(path))?,
        None => engine,
    };
    #[cfg(not(target_os = "macos"))]
    if directory.is_some() {
        return Err("Language packs require macOS".into());
    }
    let session = Session {
        engine,
        cache: Incremental::new(),
        options: Options::default(),
        last_device: Compute::Auto,
    };
    Ok(Box::into_raw(Box::new(SokolEngine(Mutex::new(session)))))
}

/// # Safety
/// `error` must be NULL or a writable pointer slot, separate from other inputs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_create(
    backend: u32,
    error: *mut *mut c_char,
) -> *mut SokolEngine {
    // SAFETY: The caller guarantees the error slot contract.
    unsafe { boundary(error, null_mut(), || create(backend, None)) }
}

/// # Safety
/// `directory` must be NULL or a readable NUL-terminated string for this call.
/// Provide an error slot as in [sokol_v1_create].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_create_with_packs(
    backend: u32,
    directory: *const c_char,
    error: *mut *mut c_char,
) -> *mut SokolEngine {
    let load = || {
        if directory.is_null() {
            return Err("Missing language pack directory".into());
        }
        // SAFETY: The caller guarantees a readable C string for this call.
        let path = unsafe { CStr::from_ptr(directory) }
            .to_str()
            .map_err(|_| "Language pack directory must be UTF-8")?;
        if path.is_empty() {
            return Err("Empty language pack directory".into());
        }
        create(backend, Some(path))
    };
    // SAFETY: The caller guarantees the error slot contract.
    unsafe { boundary(error, null_mut(), load) }
}

/// # Safety
/// Pass a live engine or NULL, and an error slot as in [sokol_v1_create].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_warm_up(
    engine: Option<&SokolEngine>,
    error: *mut *mut c_char,
) -> i32 {
    let warm = || {
        with_session(engine, |session| {
            session.engine.warm_up();
            Ok(0)
        })
    };
    // SAFETY: The caller guarantees the error slot contract.
    unsafe { boundary(error, -1, warm) }
}

/// # Safety
/// Pass a live engine or NULL, and an error slot as in [sokol_v1_create].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_reset(
    engine: Option<&SokolEngine>,
    error: *mut *mut c_char,
) -> i32 {
    let reset = || {
        with_session(engine, |session| {
            session.cache.reset();
            Ok(0)
        })
    };
    // SAFETY: The caller guarantees the error slot contract.
    unsafe { boundary(error, -1, reset) }
}

/// # Safety
/// Pass a live engine or NULL, and an error slot as in [sokol_v1_create].
/// Non-null `rgba` must identify `length` initialized, readable, immutable
/// bytes in one allocation for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_recognize(
    engine: Option<&SokolEngine>,
    rgba: *const u8,
    length: usize,
    width: u32,
    height: u32,
    stride: usize,
    flags: u32,
    error: *mut *mut c_char,
) -> *mut c_char {
    let recognize = || {
        with_session(engine, |session| {
            if rgba.is_null()
                || length > isize::MAX as usize
                || rgba.addr().checked_add(length).is_none()
            {
                return Err("Invalid RGBA pointer or length".into());
            }
            // SAFETY: The caller provides one readable buffer. Its address range
            // is non-null and representable. Frame validates stride and bounds.
            let pixels = unsafe { std::slice::from_raw_parts(rgba, length) };
            let frame = Frame::new(pixels, width, height, stride)?;
            session.recognize(frame, flags).map(CString::into_raw)
        })
    };
    // SAFETY: The caller guarantees the error slot contract.
    unsafe { boundary(error, null_mut(), recognize) }
}

/// # Safety
/// Pass NULL or an unmodified, unreleased string allocated by this library.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_free(string: *mut c_char) {
    if !string.is_null() {
        // SAFETY: This exactly reverses CString::into_raw. CString has no
        // user-defined drop code and the caller relinquishes sole ownership.
        drop(unsafe { CString::from_raw(string) });
    }
}

/// # Safety
/// Pass NULL or a live engine exactly once after all other uses have ended.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sokol_v1_destroy(engine: *mut SokolEngine) {
    if !engine.is_null() {
        // SAFETY: The caller relinquishes exclusive ownership from Box::into_raw.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(engine) })));
    }
}
