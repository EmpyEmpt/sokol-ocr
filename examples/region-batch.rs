//! Read externally detected lines in one batch.
//! Send a UTF-8 JSON header and exactly width * height * 4 raw RGBA bytes
//! per request. Coordinates are XYWH within this input buffer. Sokol may
//! return fewer lines than boxes. Match by position, never by list index.

#[cfg(all(feature = "cli", target_os = "macos"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde::Deserialize;
    use serde_json::json;
    use sokol_ocr::{Compute, Engine, Frame, Options, Rect};
    use std::{
        io::{self, BufRead, Read, Write},
        path::PathBuf,
        time::Instant,
    };

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        width: u32,
        height: u32,
        regions: Vec<[u32; 4]>,
    }

    let packs = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("Pass a language pack directory")?,
    );
    let engine = Engine::embedded(Compute::CoreMl)?.with_language_packs(&packs)?;
    engine.warm_up();
    let mut buffer = Vec::new();
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    let mut header = String::new();
    loop {
        header.clear();
        if input.by_ref().take(262_144).read_line(&mut header)? == 0 {
            break;
        }
        if !header.ends_with('\n') {
            return Err("Missing or excessive region header".into());
        }
        let req: Request = serde_json::from_str(&header)?;
        let area = u64::from(req.width) * u64::from(req.height);
        if area == 0 || area > 32 * 1024 * 1024 || req.regions.len() > 4096 {
            return Err("Invalid batch size".into());
        }
        let rects: Vec<_> = req
            .regions
            .into_iter()
            .map(|[x, y, w, h]| Rect::new(x, y, w, h))
            .collect();
        buffer.resize(area as usize * 4, 0);
        input.read_exact(&mut buffer)?;
        let frame = Frame::new(&buffer, req.width, req.height, req.width as usize * 4)?;
        let start = Instant::now();
        let (lines, _) = engine.regions_profile(frame, &rects, Options::default())?;
        let elapsed_us = start.elapsed().as_micros();
        let output = json!({"elapsed_us": elapsed_us, "lines": lines});
        serde_json::to_writer(&mut out, &output)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(not(all(feature = "cli", target_os = "macos")))]
fn main() {
    eprintln!("This example requires macOS and the cli feature.");
    std::process::exit(2);
}
