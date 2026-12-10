# How the shipped Arabic-script model was made

`arabic_rec_v5.rten` = the public **PP-OCRv5 Arabic mobile recogniser** (Apache-2.0, 1.6 M parameters) with its sequence neck and
classifier fine-tuned on synthetic lines, so that it reads Sindhi's extra letters (`ٻ ڀ ٽ ٿ ٺ ڄ ڃ ڇ ڌ ڏ ڊ ڍ ڙ ڦ ڪ ڳ ڱ ڻ`), Urdu's
letters (`ٹ ڈ ڑ ں ھ ہ ے ی ک`) and Latin words / codes inside Arabic text.  This is a research recipe, not a polished tool:
paths are hard-coded to `/tmp` and `/home/claude/ft`; adapt them.

Why only the tail: the visual backbone already knows what dots look like; what it lacked is the classifier knowledge of
rare letters.  Freezing it and caching its features makes training ~18x cheaper (it ran on 1 CPU core in about 15 minutes).

| step | script | what it does |
|---|---|---|
| 0 | `scripts/convert_arabic_model.py` | download the public ONNX, convert to `.rten` (needs `rten-convert`) |
| 1 | `gen.py`, `gen2.py`, `texts.py` | render training lines in ~10 fonts (Noto, Amiri, Lateef, Scheherazade ...) with blur / noise / JPEG / tilt. Labels are in **visual order** (what the CTC model emits). `gen2.py` only uses fonts that contain every character of a line (a font without Latin glyphs draws empty boxes: an earlier version of this recipe had that bug and it damaged Latin text) |
| 2 | `extract.py` | run the frozen backbone once, cache features at `squeeze_0` |
| 3 | `merge.py` | combine datasets |
| 4 | `train.py` | CTC fine-tune of the tail (0.33 M params); `INIT=... DATA=... VAL=... python train.py EPOCHS BUDGET_SECONDS LR` |
| 5 | `export.py` | PyTorch -> ONNX (dynamic width/batch) -> `rten-convert`; verify decode equality vs onnxruntime |
| 6 | `make_heldout.py`, `evaluate_heldout.py` | held-out sentences in seen and never-seen fonts, base vs tuned CER |

Needs: `torch`, `onnx`, `onnx2torch`, `onnxruntime`, `fonttools`, Pillow **with libraqm** (Arabic shaping) and the fonts.
Held-out evaluation uses sentences that never appear in training and fonts (DejaVu Sans, Mirza) that were never trained on.
