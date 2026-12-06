//! Layout detection (regions such as title / text / table / figure) with `rten`.
//!
//! Two model families are recognised from their output signature, so no configuration is needed:
//!   * YOLOv8 (e.g. DocLayNet):  one output `[1, 4+nc, N]`   (cx, cy, w, h, class scores)
//!   * PicoDet (PaddleDetection, e.g. PubLayNet / CDLA): 4 score maps `[1, A, nc]` + 4 box-distribution
//!     maps `[1, A, 4*(reg_max+1)]` for strides 8/16/32/64.
//! Python resizes the page to the exact `input_size()` and maps boxes back; this file does
//! normalisation, inference, decoding and NMS.
use pyo3::{exceptions::PyRuntimeError as E, prelude::*};
use rten::{Model, NodeId};
use rten_tensor::prelude::*;
use rten_tensor::Tensor;

enum Kind {
    Yolo { nc: usize },
    Pico { nc: usize, reg: usize, strides: [usize; 4], scores: [NodeId; 4], boxes: [NodeId; 4] },
}

#[pyclass]
pub struct LayoutEngine {
    model: Model,
    input: NodeId,
    outputs: Vec<NodeId>,
    kind: Kind,
    h: usize,
    w: usize,
}

fn er<T: ToString>(e: T) -> PyErr {
    E::new_err(e.to_string())
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if u <= 0.0 { 0.0 } else { inter / u }
}

/// Greedy NMS.  `agnostic` suppresses across classes too (a region should have one label).
fn nms(mut d: Vec<(usize, f32, [f32; 4])>, thr: f32, agnostic: bool, top: usize) -> Vec<(usize, f32, [f32; 4])> {
    d.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<(usize, f32, [f32; 4])> = Vec::new();
    for c in d {
        if keep.iter().all(|k| (!agnostic && k.0 != c.0) || iou(&k.2, &c.2) <= thr) {
            keep.push(c);
            if keep.len() >= top {
                break;
            }
        }
    }
    keep
}

#[pymethods]
impl LayoutEngine {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let model = Model::load_file(path).map_err(er)?;
        let input = *model.input_ids().first().ok_or_else(|| er("model has no input"))?;
        let shape = model.node_info(input).and_then(|n| n.shape()).ok_or_else(|| er("model has no input shape"))?;
        let dim = |i: usize| match shape.get(i) {
            Some(rten::Dimension::Fixed(n)) => Ok(*n),
            _ => Err(er("layout model needs a fixed input size")),
        };
        let (h, w) = (dim(2)?, dim(3)?);
        let outputs: Vec<NodeId> = model.output_ids().to_vec();
        let oshape = |id: NodeId| -> Vec<usize> {
            model
                .node_info(id)
                .and_then(|n| n.shape())
                .map(|s| s.iter().map(|d| if let rten::Dimension::Fixed(n) = d { *n } else { 0 }).collect())
                .unwrap_or_default()
        };
        let kind = if outputs.len() == 1 {
            let s = oshape(outputs[0]);
            if s.len() != 3 || s[1] < 5 {
                return Err(er(format!("unsupported layout output shape {s:?}")));
            }
            Kind::Yolo { nc: s[1] - 4 }
        } else if outputs.len() == 8 {
            // box maps have last dim 4*(reg+1) (> nc); score maps have last dim nc.  Order both by anchor count.
            let mut sc: Vec<(usize, NodeId, usize)> = vec![];
            let mut bx: Vec<(usize, NodeId, usize)> = vec![];
            for &o in &outputs {
                let s = oshape(o);
                if s.len() != 3 {
                    return Err(er(format!("unsupported layout output shape {s:?}")));
                }
                if s[2] % 4 == 0 && s[2] >= 16 { bx.push((s[1], o, s[2])) } else { sc.push((s[1], o, s[2])) }
            }
            if sc.len() != 4 || bx.len() != 4 {
                return Err(er("could not tell score maps from box maps"));
            }
            sc.sort_by(|a, b| b.0.cmp(&a.0));
            bx.sort_by(|a, b| b.0.cmp(&a.0));
            let nc = sc[0].2;
            let reg = bx[0].2 / 4 - 1;
            Kind::Pico {
                nc,
                reg,
                strides: [8, 16, 32, 64],
                scores: [sc[0].1, sc[1].1, sc[2].1, sc[3].1],
                boxes: [bx[0].1, bx[1].1, bx[2].1, bx[3].1],
            }
        } else {
            return Err(er(format!("unsupported layout model: {} outputs", outputs.len())));
        };
        Ok(Self { model, input, outputs, kind, h, w })
    }

    /// (height, width) the page must be resized to.
    fn input_size(&self) -> (usize, usize) {
        (self.h, self.w)
    }

    /// "yolo" or "picodet"
    fn family(&self) -> &'static str {
        match self.kind {
            Kind::Yolo { .. } => "yolo",
            Kind::Pico { .. } => "picodet",
        }
    }

    fn num_classes(&self) -> usize {
        match self.kind {
            Kind::Yolo { nc } | Kind::Pico { nc, .. } => nc,
        }
    }

    /// `rgb`: exactly `h*w*3` bytes.  Returns `(class, score, [x0,y0,x1,y1])` in *input-pixel* coordinates.
    #[pyo3(signature = (rgb, conf=0.25, iou_thr=0.5, agnostic=true))]
    fn detect(&self, py: Python<'_>, rgb: &[u8], conf: f32, iou_thr: f32, agnostic: bool) -> PyResult<Vec<(usize, f32, [f32; 4])>> {
        let (h, w) = (self.h, self.w);
        if rgb.len() != h * w * 3 {
            return Err(er(format!("expected {}x{} RGB bytes ({}), got {}", w, h, h * w * 3, rgb.len())));
        }
        py.allow_threads(|| {
            let (mean, std) = match self.kind {
                Kind::Pico { .. } => ([0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225]),
                Kind::Yolo { .. } => ([0.0; 3], [1.0; 3]),
            };
            let mut data = vec![0f32; 3 * h * w];
            for i in 0..h * w {
                for c in 0..3 {
                    data[c * h * w + i] = (rgb[i * 3 + c] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
            let input = Tensor::from_data(&[1, 3, h, w], data);
            let outs = self.model.run(vec![(self.input, input.view().into())], &self.outputs, None).map_err(er)?;
            let get = |id: NodeId| -> PyResult<Vec<f32>> {
                let i = self.outputs.iter().position(|o| *o == id).ok_or_else(|| er("output missing"))?;
                let t: Tensor<f32> = outs[i].clone().try_into().map_err(er)?;
                Ok(t.to_vec())
            };
            let mut dets: Vec<(usize, f32, [f32; 4])> = Vec::new();
            match &self.kind {
                Kind::Yolo { nc } => {
                    let o = get(self.outputs[0])?;
                    let n = o.len() / (4 + nc);
                    for i in 0..n {
                        let (mut best, mut bc) = (0f32, 0usize);
                        for c in 0..*nc {
                            let s = o[(4 + c) * n + i];
                            if s > best {
                                best = s;
                                bc = c;
                            }
                        }
                        if best >= conf {
                            let (cx, cy, bw, bh) = (o[i], o[n + i], o[2 * n + i], o[3 * n + i]);
                            dets.push((bc, best, [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]));
                        }
                    }
                }
                Kind::Pico { nc, reg, strides, scores, boxes } => {
                    let bins = reg + 1;
                    for k in 0..4 {
                        let st = strides[k];
                        let (fh, fw) = ((h + st - 1) / st, (w + st - 1) / st);
                        let sc = get(scores[k])?;
                        let bd = get(boxes[k])?;
                        for a in 0..fh * fw {
                            let (mut best, mut bc) = (0f32, 0usize);
                            for c in 0..*nc {
                                let s = sc[a * nc + c];
                                if s > best {
                                    best = s;
                                    bc = c;
                                }
                            }
                            if best < conf {
                                continue;
                            }
                            let (cx, cy) = (((a % fw) as f32 + 0.5) * st as f32, ((a / fw) as f32 + 0.5) * st as f32);
                            let mut d = [0f32; 4];
                            for side in 0..4 {
                                let v = &bd[a * 4 * bins + side * bins..a * 4 * bins + (side + 1) * bins];
                                let m = v.iter().cloned().fold(f32::MIN, f32::max);
                                let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
                                let z: f32 = e.iter().sum();
                                d[side] = e.iter().enumerate().map(|(j, x)| x / z * j as f32).sum::<f32>() * st as f32;
                            }
                            dets.push((bc, best, [cx - d[0], cy - d[1], cx + d[2], cy + d[3]]));
                        }
                    }
                }
            }
            Ok(nms(dets, iou_thr, agnostic, 100))
        })
    }
}
