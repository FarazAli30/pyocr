//! Line recogniser for PP-OCR style CTC models (e.g. the Arabic-script PP-OCRv5 model), run with `rten`.
//!
//! Input `[1, 3, H, W]` (H fixed, W dynamic), values `(x/255 - 0.5)/0.5`, channels in BGR order (as PaddleOCR trains);
//! output `[1, T, classes]` probabilities, class 0 = CTC blank.  Greedy CTC decoding happens here; the dictionary
//! (class -> character) and all geometry live on the Python side.
use pyo3::{exceptions::PyRuntimeError as E, prelude::*};
use rten::{Model, NodeId};
use rten_tensor::prelude::*;
use rten_tensor::Tensor;

#[pyclass]
pub struct RecEngine {
    model: Model,
    input: NodeId,
    output: NodeId,
    h: usize,
    classes: usize,
}

fn er<T: ToString>(e: T) -> PyErr {
    E::new_err(e.to_string())
}

#[pymethods]
impl RecEngine {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let model = Model::load_file(path).map_err(er)?;
        let input = *model.input_ids().first().ok_or_else(|| er("model has no input"))?;
        let output = *model.output_ids().first().ok_or_else(|| er("model has no output"))?;
        let ishape = model.node_info(input).and_then(|n| n.shape()).ok_or_else(|| er("no input shape"))?;
        let h = match ishape.get(2) {
            Some(rten::Dimension::Fixed(n)) => *n,
            _ => return Err(er("recognition model needs a fixed input height")),
        };
        let oshape = model.node_info(output).and_then(|n| n.shape()).ok_or_else(|| er("no output shape"))?;
        let classes = match oshape.last() {
            Some(rten::Dimension::Fixed(n)) => *n,
            _ => return Err(er("recognition model needs a fixed class count")),
        };
        Ok(Self { model, input, output, h, classes })
    }

    fn height(&self) -> usize {
        self.h
    }

    fn num_classes(&self) -> usize {
        self.classes
    }

    /// `rgb`: exactly `height*w*3` bytes (RGB order).  Returns `(decoded, steps)` where `decoded` is
    /// `[(class, timestep, probability)]` for every emitted (non-blank, de-duplicated) CTC symbol.
    #[pyo3(signature = (rgb, w, bgr=true))]
    fn recognize(&self, py: Python<'_>, rgb: &[u8], w: usize, bgr: bool) -> PyResult<(Vec<(usize, usize, f32)>, usize)> {
        let h = self.h;
        if w == 0 || rgb.len() != h * w * 3 {
            return Err(er(format!("expected {}x{} RGB bytes ({}), got {}", w, h, h * w * 3, rgb.len())));
        }
        py.allow_threads(|| {
            let mut data = vec![0f32; 3 * h * w];
            for i in 0..h * w {
                for c in 0..3 {
                    let src = if bgr { 2 - c } else { c };
                    data[c * h * w + i] = (rgb[i * 3 + src] as f32 / 255.0 - 0.5) / 0.5;
                }
            }
            let input = Tensor::from_data(&[1, 3, h, w], data);
            let outs = self.model.run(vec![(self.input, input.view().into())], &[self.output], None).map_err(er)?;
            let t: Tensor<f32> = outs[0].clone().try_into().map_err(er)?;
            let v = t.to_vec();
            let c = self.classes;
            let steps = v.len() / c;
            let mut out = Vec::new();
            let mut prev = 0usize;
            for s in 0..steps {
                let row = &v[s * c..(s + 1) * c];
                let (mut best, mut bi) = (f32::MIN, 0usize);
                for (i, x) in row.iter().enumerate() {
                    if *x > best {
                        best = *x;
                        bi = i;
                    }
                }
                if bi != 0 && bi != prev {
                    out.push((bi, s, best));
                }
                prev = bi;
            }
            Ok((out, steps))
        })
    }
}
