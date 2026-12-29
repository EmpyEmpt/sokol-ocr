//! Rendered training pages → exact production OCR inputs. The detector
//! receives only the image. Ground truth selects and labels its good boxes.
use clap::Parser;
use serde::Deserialize;
use serde_json::json;
use sokol_ocr::{Frame, Rect, detect, training_strip};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Component, PathBuf};

#[derive(Parser)]
struct Args {
    /// Directory containing the rendered training split and train.jsonl.
    source: PathBuf,
    /// New directory for raw CTC records and their provenance.
    output: PathBuf,
    #[arg(long, default_value_t = 0)]
    first: usize,
    #[arg(long)]
    count: Option<usize>,
    /// DOM regions surround whole controls. Restrict each to a single
    /// contained line and check label agreement separately before use.
    #[arg(long)]
    element_labels: bool,
}

#[derive(Deserialize)]
struct Target {
    bbox: [u32; 4],
    text: String,
    lang: String,
    angle: f64,
}

#[derive(Deserialize)]
struct Page {
    file: PathBuf,
    width: u32,
    height: u32,
    lines: Vec<Target>,
}

// Intersect both ways. An IoU threshold alone silently clips first or last
// characters in long labels, which are often the smallest punctuation.
fn covers(rect: Rect, truth: Rect) -> bool {
    let Some(common) = truth.intersection(rect) else {
        return false;
    };
    common.width.saturating_add(1) >= truth.width
        && common.height.saturating_add(1) >= truth.height
        && common.area() * 100 >= 90 * truth.area()
        && common.area() * 100 >= 68 * rect.area()
}

fn label(t: &Target) -> Rect {
    let [x, y, w, h] = t.bbox;
    Rect::new(x, y, w, h)
}

// Unlike an ink box, the target can contain CSS padding. Reject elements
// containing several detected lines rather than labeling each with all text.
fn inside(rect: Rect, element: Rect) -> bool {
    let Some(c) = rect.intersection(element) else {
        return false;
    };
    c.width.saturating_add(2) >= rect.width
        && c.height.saturating_add(2) >= rect.height
        && c.area() * 100 >= 77 * rect.area()
        && element.height <= 6 * rect.height + 8
        && element.width <= 14 * rect.width + 16
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let input = BufReader::new(File::open(args.source.join("train.jsonl"))?);
    std::fs::create_dir(&args.output)?;
    let mut records = BufWriter::new(File::create_new(args.output.join("strips.bin"))?);
    let mut index = BufWriter::new(File::create_new(args.output.join("index.jsonl"))?);
    let mut stats = BTreeMap::<&str, usize>::new();
    let mut offset = 0usize;
    for (page_id, row) in input
        .lines()
        .enumerate()
        .skip(args.first)
        .take(args.count.unwrap_or(usize::MAX))
    {
        let page: Page = serde_json::from_str(&row?)?;
        if !page.file.starts_with("train")
            || page
                .file
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(format!("invalid training image path {:?}", page.file).into());
        }
        let rgba = image::open(args.source.join(&page.file))?.into_rgba8();
        let (w, h) = rgba.dimensions();
        if (w, h) != (page.width, page.height) {
            return Err(format!("bad training geometry on page {page_id}").into());
        }
        let frame = Frame::new(&rgba, w, h, w as usize * 4)?;
        let boxes = detect(frame)?;
        *stats.entry("pages").or_default() += 1;
        *stats.entry("candidates").or_default() += boxes.len();
        *stats.entry("labels").or_default() += page.lines.len();
        let mut used = vec![false; page.lines.len()];
        for &bbox in &boxes {
            let mut hits = page.lines.iter().enumerate().filter(|(_, l)| {
                let r = label(l);
                if args.element_labels {
                    inside(bbox, r)
                } else {
                    r.intersection(bbox)
                        .is_some_and(|x| x.area() * 10 >= r.area())
                }
            });
            let Some((id, t)) = hits.next() else {
                *stats.entry("unlabeled_box").or_default() += 1;
                continue;
            };
            let gt = label(t);
            let ambiguous = if args.element_labels {
                boxes
                    .iter()
                    .any(|&b| b != bbox && inside(b, gt) && b.width > 2 * b.height)
            } else {
                !covers(bbox, gt)
            };
            if used[id] || hits.next().is_some() || ambiguous {
                *stats.entry("ambiguous_geometry").or_default() += 1;
                continue;
            }
            if t.angle != 0.0 || t.text.trim().is_empty() || t.text.len() > u16::MAX as usize {
                *stats.entry("unsupported").or_default() += 1;
                continue;
            }
            let Some((content, width, pixels)) = training_strip(frame, bbox) else {
                *stats.entry("empty_or_long").or_default() += 1;
                continue;
            };
            let complete = if args.element_labels {
                inside(content, gt)
            } else {
                covers(content, gt)
            };
            if !complete {
                *stats.entry("partial_ink").or_default() += 1;
                continue;
            }
            used[id] = true;
            records.write_all(&(width as u16).to_le_bytes())?;
            records.write_all(&(t.text.len() as u16).to_le_bytes())?;
            records.write_all(t.text.as_bytes())?;
            records.write_all(&pixels)?;
            let bytes = 4 + t.text.len() + pixels.len();
            writeln!(
                index,
                "{}",
                json!({"page":page_id, "line":id, "offset":offset,
                "bytes":bytes, "lang":t.lang, "box":bbox, "ink":content})
            )?;
            offset += bytes;
            *stats.entry("retained").or_default() += 1;
        }
    }
    records.flush()?;
    index.flush()?;
    let text = serde_json::to_string_pretty(&stats)?;
    std::fs::write(args.output.join("inventory.json"), &text)?;
    println!("{text}");
    Ok(())
}
