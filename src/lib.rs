//! pyocr core: thin PyO3 wrapper around the `ocrs` engine.
//!
//! `run` returns the *line structure* (not a flat word list) together with the
//! oriented angle of every line and the x-extent of every character, so the
//! Python layer can de-skew pages, split merged words (table cells) and keep
//! the engine's own line grouping.
mod layout;
mod recog;
use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};
use pyo3::{exceptions::PyRuntimeError as E, prelude::*};

const AB: &str = " 0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~€ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// (char, left, right)
type Ch = (char, f32, f32);
/// (text, [left, top, right, bottom], chars)
type W = (String, [f32; 4], Vec<Ch>);
/// (angle in degrees, clockwise-positive, words)
type L = (f32, Vec<W>);

fn er<T: ToString>(e: T) -> PyErr {
    E::new_err(e.to_string())
}
fn ld(p: &str) -> PyResult<rten::Model> {
    rten::Model::load_file(p).map_err(er)
}

#[pyclass]
struct Engine(OcrEngine);

impl Engine {
    fn prep(&self, b: &[u8], w: u32, h: u32) -> PyResult<ocrs::OcrInput> {
        if (w as usize) * (h as usize) * 3 != b.len() {
            return Err(er("buffer size does not match width*height*3 (RGB8 expected)"));
        }
        let s = ImageSource::from_bytes(b, (w, h)).map_err(er)?;
        self.0.prepare_input(s).map_err(er)
    }
}

#[pymethods]
impl Engine {
    #[new]
    fn new(d: &str, r: &str) -> PyResult<Self> {
        let p = OcrEngineParams {
            detection_model: Some(ld(d)?),
            recognition_model: Some(ld(r)?),
            alphabet: Some(AB.into()),
            ..Default::default()
        };
        Ok(Self(OcrEngine::new(p).map_err(er)?))
    }

    /// Detection only (fast): axis-aligned boxes of every word-like blob.
    /// Used to guess whether a page is rotated by 90/270 degrees.
    fn probe(&self, py: Python<'_>, b: &[u8], w: u32, h: u32) -> PyResult<Vec<[f32; 4]>> {
        let i = self.prep(b, w, h)?;
        py.allow_threads(|| {
            let f = self.0.detect_words(&i).map_err(er)?;
            Ok(f.iter()
                .map(|r| {
                    let r = ocrs_rect(r);
                    [r.0, r.1, r.2, r.3]
                })
                .collect())
        })
    }

    /// Full pipeline. Returns lines in reading order.
    fn run(&self, py: Python<'_>, b: &[u8], w: u32, h: u32) -> PyResult<Vec<L>> {
        let i = self.prep(b, w, h)?;
        py.allow_threads(|| {
            let f = self.0.detect_words(&i).map_err(er)?;
            let l = self.0.find_text_lines(&i, &f);
            let out = self.0.recognize_text(&i, &l).map_err(er)?;
            let mut res: Vec<L> = Vec::new();
            for line in out.into_iter().flatten() {
                let up = line.rotated_rect().up_axis();
                // up = (x, y) with y pointing down; angle is the clockwise tilt of the baseline
                let ang = up.x.atan2(-up.y).to_degrees();
                let words: Vec<W> = line
                    .words()
                    .filter(|w| !w.to_string().trim().is_empty())
                    .map(|w| {
                        let r = w.bounding_rect();
                        let chars = w
                            .chars()
                            .iter()
                            .map(|c| (c.char, c.rect.left() as f32, c.rect.right() as f32))
                            .collect();
                        (
                            w.to_string(),
                            [r.left() as f32, r.top() as f32, r.right() as f32, r.bottom() as f32],
                            chars,
                        )
                    })
                    .collect();
                if !words.is_empty() {
                    res.push((ang, words));
                }
            }
            Ok(res)
        })
    }
}

fn ocrs_rect(r: &rten_imageproc::RotatedRect) -> (f32, f32, f32, f32) {
    use rten_imageproc::BoundingRect;
    let b = r.bounding_rect();
    (b.left(), b.top(), b.right(), b.bottom())
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_class::<layout::LayoutEngine>()?;
    m.add_class::<recog::RecEngine>()
}
