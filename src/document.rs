//! Optional whole-page layout. Estimate an image-only vertical displacement
//! field from local projections, then recognize in the corrected coordinates.

use crate::{Engine, Frame, Line, Options, Profile, Rect};
use std::time::Instant;

mod bands;
mod gutters;
mod order;
pub use order::order;
mod projection;
mod rectify;

/// A detector sees the straightened image, before any coordinate remapping.
/// It must return bounded, nonempty rectangles in those image coordinates.
pub type Locator<'a> = dyn Fn(Frame<'_>) -> Result<Vec<Rect>, String> + 'a;

/// Configure a page read. The default uses the geometric line finder,
/// straightens the page and restores reading order without re-reading text.
pub struct Pipeline<'a> {
    /// Use a learned or caller-supplied detector instead of geometric layout.
    pub locator: Option<&'a Locator<'a>>,
    /// Straighten curved pages and reconstruct columns before returning lines.
    pub straighten: bool,
    /// Re-read uncertain lines. Ignored for literal requests.
    pub revisit: bool,
}

impl Default for Pipeline<'_> {
    fn default() -> Self {
        Self {
            locator: None,
            straighten: true,
            revisit: false,
        }
    }
}

// Fit the transforms in sequence. Keep both inverse maps and only the
// last raster through recognition and any geometry-sensitive passes.
struct Geometry {
    turn: Option<crate::orientation::page::Turn>,
    page: Option<rectify::Page>,
}

impl Geometry {
    fn new(frame: Frame<'_>, enabled: bool) -> Result<Self, String> {
        frame.validate()?;
        if !enabled {
            return Ok(Self {
                turn: None,
                page: None,
            });
        }
        let mut turn = crate::orientation::page::Turn::estimate(frame);
        let upright = match &turn {
            Some(t) => t.view()?,
            None => frame,
        };
        let page = rectify::Page::make(upright);
        if page.is_some()
            && let Some(t) = &mut turn
        {
            t.release_pixels();
        }
        Ok(Self { turn, page })
    }

    fn view<'a>(&'a self, raw: Frame<'a>) -> Result<Frame<'a>, String> {
        if let Some(page) = &self.page {
            page.view()
        } else if let Some(turn) = &self.turn {
            turn.view()
        } else {
            Ok(raw)
        }
    }

    fn restore(&self, rect: &mut Rect) {
        if let Some(page) = &self.page {
            *rect = page.original(*rect);
        }
        if let Some(turn) = &self.turn {
            *rect = turn.original(*rect);
        }
    }
}

impl Pipeline<'_> {
    fn locate(&self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        if let Some(locate) = self.locator {
            let mut rects = locate(frame)?;
            if rects.len() > crate::engine::MAX_LINES
                || rects.iter().any(|r| frame.crop(*r).is_none())
                || rects.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
            {
                return Err("Invalid or excessive document regions".into());
            }
            // The locator can be supplied by a caller. Check its coordinates
            // before examining the proposed pixels for hidden column gaps.
            if self.straighten {
                gutters::split(frame, &mut rects);
                if rects.len() > crate::engine::MAX_LINES {
                    return Err("Too many document columns".into());
                }
            }
            return Ok(rects);
        }
        if self.straighten {
            lines(frame)
        } else {
            crate::detect(frame)
        }
    }

    /// Find lines and return their envelopes in the original coordinates.
    pub fn detect(&self, frame: Frame<'_>) -> Result<Vec<Rect>, String> {
        let geometry = Geometry::new(frame, self.straighten)?;
        let mut boxes = self.locate(geometry.view(frame)?)?;
        for rect in &mut boxes {
            geometry.restore(rect);
        }
        Ok(boxes)
    }

    /// Detect and read the complete page with one coordinate transformation.
    pub fn profile(
        &self,
        engine: &Engine,
        frame: Frame<'_>,
        options: Options,
    ) -> Result<(Vec<Line>, Profile), String> {
        self.profile_with(engine, frame, options, |_, _, _| {})
    }

    /// Apply a caller-supplied recognition pass in corrected page coordinates.
    /// The callback is skipped for literal reads. Attribute the extra time to
    /// the appropriate profile field. Total time is measured by the pipeline.
    pub fn profile_with(
        &self,
        engine: &Engine,
        frame: Frame<'_>,
        options: Options,
        refine: impl FnOnce(Frame<'_>, &mut [Line], &mut Profile),
    ) -> Result<(Vec<Line>, Profile), String> {
        if options.line {
            return Err("Document layout requires a full page".into());
        }
        let start = Instant::now();
        let geometry = Geometry::new(frame, self.straighten)?;
        let corrected = geometry.view(frame)?;
        let extra = start.elapsed().as_micros() as u64;
        let (mut lines, mut stats) = engine.page_profile(corrected, options, |f| self.locate(f))?;
        if self.revisit && !options.literal {
            engine.document_revisit(corrected, &mut lines, &mut stats)?;
        }
        if !options.literal {
            refine(corrected, &mut lines, &mut stats);
        }
        // Use the narrow baseline heights for ordering. Source envelopes
        // grow on a slanted page, and can intersect the next row.
        if self.straighten {
            order(&mut lines);
        }
        for line in &mut lines {
            geometry.restore(&mut line.rect);
            for word in &mut line.words {
                geometry.restore(&mut word.rect);
            }
        }
        stats.detect_us += extra;
        stats.total_us = start.elapsed().as_micros() as u64;
        Ok((lines, stats))
    }
}

pub(crate) fn lines(frame: Frame<'_>) -> Result<Vec<Rect>, String> {
    let mut boxes = crate::detect(frame)?;
    bands::repair(frame, &mut boxes);
    gutters::split(frame, &mut boxes);
    if boxes.len() > crate::engine::MAX_LINES
        || boxes.iter().map(|r| r.area()).sum::<u64>() > frame.bounds().area() * 4
    {
        return Err("Too many overlapping document regions".into());
    }
    Ok(boxes)
}
