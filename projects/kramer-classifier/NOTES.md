# HAM10000 notes and data setup

This is a 7-class HAM10000 dermoscopy learning demo. The dataset is adult skin lesions, not neonatal jaundice. The model is a pretrained backbone with a fine-tuned classifier.

The Kramer name refers to the Kramer dermal zones for neonatal jaundice (Kramer 1969). This project does not train on jaundice photos.

## Data setup (run once on a fresh machine)

**1. Download HAM10000** from Harvard Dataverse (free, no login):
https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T

Download `dataverse_files.zip` (~3GB) and unzip it. If Dataverse is unavailable, the same images are the ISIC 2018 Task 3 training set, and `HAM10000_metadata.csv` must still be the file with `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, and `localization`.

**2. Extract the images** into a flat folder:
```bash
cd ~/Downloads/dataverse_files
unzip HAM10000_images_part_1.zip -d images
unzip HAM10000_images_part_2.zip -d images
```

**3. Install dependencies** (from `projects/kramer-classifier/`):
```bash
pip3 install -r requirements.txt
```

**4. Split into train/val/test** (run from `projects/kramer-classifier/`):
```bash
python3 src/prepare_data.py \
  --images_dir ~/Downloads/dataverse_files/images \
  --metadata   ~/Downloads/dataverse_files/HAM10000_metadata \
  --output_dir data
```

Expected output: 5229 train / 1120 val / 1121 test images across 7 classes.
The `data/` folder is gitignored — never commit images.

## Frozen Run 2 eval

```bash
python3 src/eval_run2.py
```

The command checks `results/run2_metrics.json`. It uses `results/v2/best_model.pt` when that file matches SHA-256 `c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9`. Otherwise it downloads the public Space `model.onnx` (SHA-256 `73a742d9661492730211a131436c00165256ebf277e4136a00df7326dce53feb`).

The `.pt` is gitignored and is not published from this repository. The ONNX is the file a clone can fetch today.

See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for Run 1, Run 2, Run 3, temperature scaling, and retired snapshots.

Bootstrap intervals and the `dx_type` slice:

```bash
python3 src/eval_intervals.py --metadata ~/Downloads/dataverse_files/HAM10000_metadata
```

Metadata fairness tables and the skin-ring luminance check:

```bash
python3 src/eval_fairness.py --metadata ~/Downloads/dataverse_files/HAM10000_metadata
```

ONNX export needs the hashed `.pt`. Without it, `python3 src/eval_onnx_parity.py` records that parity is blocked. INT8 and the preprocess check can run from the public Space ONNX and `space/preprocess.js`:

```bash
python3 src/quantize_int8.py
python3 src/check_preprocess.py
```

Macro-F1 retrain and ablation, without replacing the frozen snapshot:

```bash
python3 src/run_ablation.py
# If a 5-epoch run cannot finish, keep one shared budget.
# The stored epoch_budget_note follows --epochs unless --epoch-note is set.
python3 src/run_ablation.py --epochs 1 --id-suffix _e1 --only frozen_resnet50_macro_f1
```



