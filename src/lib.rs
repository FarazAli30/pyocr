use ocrs::{ImageSource, OcrEngine, OcrEngineParams, TextItem};
use pyo3::{exceptions::PyRuntimeError as E, prelude::*};

const AB: &str = " 0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~€ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

fn er<T: ToString>(error: T) -> PyErr {
    E::new_err(error.to_string())
}

fn ld(path: &str) -> PyResult<rten::Model> {
    rten::Model::load_file(path).map_err(er)
}

#[pyclass]
struct Engine(OcrEngine);

#[pymethods]
impl Engine {
    #[new]
    fn new(detection_model: &str, recognition_model: &str) -> PyResult<Self> {
        let params = OcrEngineParams {
            detection_model: Some(ld(detection_model)?),
            recognition_model: Some(ld(recognition_model)?),
            alphabet: Some(AB.into()),
            ..Default::default()
        };
        Ok(Self(OcrEngine::new(params).map_err(er)?))
    }

    fn run(&self, bytes: &[u8], width: u32, height: u32) -> PyResult<Vec<Vec<(String, [f32; 4])>>> {
        let source = ImageSource::from_bytes(bytes, (width, height)).map_err(er)?;
        let input = self.0.prepare_input(source).map_err(er)?;
        let words = self.0.detect_words(&input).map_err(er)?;
        let text_lines = self.0.find_text_lines(&input, &words);
        let recognized = self.0.recognize_text(&input, &text_lines).map_err(er)?;

        // Recognition returns Vec<Option<TextLine>>: a line can fail recognition.
        // Convert every entry to its word list and represent an unrecognized line
        // as an empty list, rather than trying to collect Option values directly.
        Ok(recognized
            .into_iter()
            .map(|line| {
                line.map(|line| {
                    line.words()
                        .filter(|word| !word.to_string().trim().is_empty())
                        .map(|word| {
                            let rect = word.bounding_rect();
                            (
                                word.to_string(),
                                [rect.left(), rect.top(), rect.right(), rect.bottom()],
                            )
                        })
                        .collect()
                })
                .unwrap_or_default()
            })
            .collect())
    }
}

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Engine>()
}
