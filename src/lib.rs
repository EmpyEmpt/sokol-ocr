//! On-device OCR for multilingual screen text.
//!
//! Construct one [Engine] on a worker thread and reuse it across frames.
//! [Frame] borrows the caller's RGBA pixels. [Incremental] is an optional,
//! single-source session that keeps its own previous frame until reset.

mod types;
pub use types::{Frame, Line, Options, Rect, Word};
include!(concat!(env!("OUT_DIR"), "/alphabet.rs"));
mod adaptation;
mod backend;
mod calibration;
#[cfg(feature = "cli")]
pub mod compact;
#[cfg(target_os = "macos")]
mod coreml;
mod cpu;
mod decode;
#[cfg(target_os = "macos")]
pub mod dense;
pub mod document;
mod document_read;
mod engine;
mod fragments;
mod incremental;
#[cfg(target_os = "macos")]
mod indic;
#[cfg(target_os = "macos")]
mod inline;
pub mod language;
mod layout;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod multilingual;
pub mod notation;
mod order;
mod orientation;
mod preprocess;
#[cfg(target_os = "macos")]
mod quoted;
#[cfg(target_os = "macos")]
pub mod scene;
#[cfg(target_os = "macos")]
pub mod scene_detect;
#[cfg(target_os = "macos")]
mod script_router;
#[cfg(target_os = "macos")]
pub mod world;

pub use backend::Compute;
pub use calibration::{Calibration, calibrate};
pub use engine::{Engine, Profile, detect};
pub use fragments::join_fragments;
pub use incremental::{Incremental, Update, UpdateStats};

/// The training exporter must see the same normalization as the runtime.
/// Skip multi-window text because its transcript is only known as a whole.
#[cfg(feature = "training-data")]
pub fn training_strip(frame: Frame<'_>, rect: Rect) -> Option<(Rect, usize, Vec<u8>)> {
    let mut parts = preprocess::prepare_parts(frame, rect, false);
    if parts.len() != 1 {
        return None;
    }
    let strip = parts.pop()?;
    let pixels = strip
        .data
        .into_iter()
        .map(|x| (x.mul_add(127.5, 127.5)).round() as u8)
        .collect();
    Some((strip.content, strip.width, pixels))
}

/// Training step of the embedded exports, validated at build time.
pub const MODEL_STEP: &str = env!("SOKOL_MODEL_STEP");
/// Source checkpoint identity shared by every embedded compute path.
pub const CHECKPOINT: &str = env!("SOKOL_CHECKPOINT");

/// Languages supported by the embedded screen recognizer without external models.
/// The original bilingual export remains loadable in historical builds.
pub const EMBEDDED_LANGUAGES: &[&str] = if ALPHABET.len() >= 448 {
    &[
        "en", "ru", "es", "fr", "de", "pt", "it", "nl", "tr", "pl", "uk", "vi", "id", "cs", "sv",
        "ro",
    ]
} else {
    &["en", "ru"]
};
