use ocrs::{ImageSource,OcrEngine,OcrEngineParams,TextItem};
use pyo3::{exceptions::PyRuntimeError as E,prelude::*};
const AB:&str=" 0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~€ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
fn er<T:ToString>(e:T)->PyErr{E::new_err(e.to_string())}
fn ld(p:&str)->PyResult<rten::Model>{rten::Model::load_file(p).map_err(er)}
#[pyclass]
struct Engine(OcrEngine);
#[pymethods]
impl Engine{
#[new]
fn new(d:&str,r:&str)->PyResult<Self>{
let p=OcrEngineParams{detection_model:Some(ld(d)?),recognition_model:Some(ld(r)?),alphabet:Some(AB.into()),..Default::default()};
Ok(Self(OcrEngine::new(p).map_err(er)?))}
fn run(&self,b:&[u8],w:u32,h:u32)->PyResult<Vec<Vec<(String,[f32;4])>>>{
let s=ImageSource::from_bytes(b,(w,h)).map_err(er)?;
let i=self.0.prepare_input(s).map_err(er)?;
let f=self.0.detect_words(&i).map_err(er)?;
let l=self.0.find_text_lines(&i,&f);
Ok(self.0.recognize_text(&i,&l).map_err(er)?.into_iter().flatten().map(|l|l.words().filter(|w|!w.to_string().trim().is_empty()).map(|w|{let r=w.bounding_rect();(w.to_string(),[r.left() as f32,r.top() as f32,r.right() as f32,r.bottom() as f32])}).collect::<Vec<_>>()).filter(|l|!l.is_empty()).collect())}
}
#[pymodule]
fn _core(m:&Bound<'_,PyModule>)->PyResult<()>{m.add_class::<Engine>()}
