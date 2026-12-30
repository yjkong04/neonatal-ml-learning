# HAM10000 7-class learning demo

This is a 7-class HAM10000 dermoscopy learning demo. It trains a ResNet50 head on public adult skin-lesion photos and reports imbalance, calibration, and a weak brightness proxy.

The Kramer name refers to the Kramer dermal zones for neonatal jaundice (Kramer 1969). This project does not train on jaundice photos.

**Status:** Complete as a learning trail. A clone can rebuild the frozen test numbers with `python3 src/eval_run2.py` after the HAM10000 split in [NOTES.md](NOTES.md). Experiment history: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## Honest framing (read this first)

This is a learning project, not a deployable model. The architecture is a pretrained ResNet50 with a fine-tuned classifier head. The training data is adult dermoscopy.

**What this project demonstrates:** end-to-end image classification, transfer learning, handling severe class imbalance, evaluation beyond raw accuracy.

**What this project does NOT demonstrate:** validation on real neonatal jaundice, clinical readiness, or skin-tone fairness on the actual target population.

## Background — Kramer scale

The Kramer scale (Kramer 1969) describes the cephalocaudal progression of jaundice in newborns through five visual zones:

- **Zone 1:** Face and neck
- **Zone 2:** Upper trunk
- **Zone 3:** Lower trunk and thighs
- **Zone 4:** Arms and lower legs
- **Zone 5:** Palms and soles

Higher zones correspond to higher serum bilirubin levels and greater clinical urgency. Visual Kramer assessment is widely used as a screening tool in resource-limited settings where transcutaneous bilirubinometers are unavailable.

## Dataset — HAM10000

Harvard Dataverse, about 10k dermoscopy images across 7 lesion classes. After a stratified 70/15/15 split: 5229 train / 1120 val / 1121 test. Severely imbalanced: `nv` (melanocytic nevi) is about 72% of training data, `df` (dermatofibroma) is under 2%. That imbalance is the point of the exercise. A model can look accurate by predicting the common class.

Data setup instructions in [NOTES.md](NOTES.md). `data/` is gitignored — images are never committed.

## Approach

1. Stratified 70/15/15 split using [src/prepare_data.py](src/prepare_data.py).
2. EDA — class distribution, image dimensions, sample images per class. See [notebooks/01-eda.ipynb](notebooks/01-eda.ipynb).
3. Train ResNet50 with the backbone frozen, two runs back-to-back. See [notebooks/02-baseline-resnet.ipynb](notebooks/02-baseline-resnet.ipynb):
   - **Run 1** — no imbalance correction. Watch it fail on minority classes.
   - **Run 2** — class-weighted cross-entropy. Same architecture, same data, same LR. Compare.
4. Held-out test-set evaluation on the winning run. *(done — see notebook 03 Part A)*
5. Calibration analysis — reliability diagram, ECE. *(done — see notebook 03 Part B)*
6. Skin-tone fairness audit using a brightness proxy. See [notebooks/03-skin-tone-fairness.ipynb](notebooks/03-skin-tone-fairness.ipynb). *(done — Part C)*
7. **Run 3** — lighting-robust augmentation. Same class weighting as Run 2; only the training augmentation changes. Benchmarked against Run 2 using the same brightness-tertile proxy. See [notebooks/04-lighting-robustness.ipynb](notebooks/04-lighting-robustness.ipynb).

## Results

### Validation set — Run 1 vs Run 2 (the class-weighting comparison)

Frozen Run 2 numbers live in [`results/run2_metrics.json`](results/run2_metrics.json). The checkpoint is `results/v2/best_model.pt`, SHA-256 `c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9`. The `.pt` is gitignored. The older 0.7244 / 0.0833 and 0.7136 / 0.0690 snapshots are retired.

These validation rows are the notebook 02 saved classification reports.

| Metric | Run 1 — no weighting | Run 2 — class-weighted |
|---|---|---|
| Val accuracy | 0.8009 | 0.6938 |
| Macro-avg F1 | 0.47 | 0.46 |
| `df` recall | 0.18 | 0.64 |
| `vasc` recall | 0.20 | 0.47 |
| `mel` recall | 0.22 | 0.47 |
| `nv` recall | 0.95 | 0.75 |

Run 1 looks better on raw accuracy, but it's mostly predicting `nv` for everything — the dominant class makes that strategy "work." Run 2's accuracy drops because the model stops using that shortcut, and minority-class recall rises in exchange (`df` 0.18 to 0.64, `vasc` 0.20 to 0.47). That tradeoff is the whole point of the comparison. Older write-ups quoted Run 1 val accuracy 0.7964 and `vasc` recall 0.07; those figures do not match the saved notebook 02 report.

![Run 1 vs Run 2 confusion matrices](results/comparison.png)

### Held-out test — Run 2 (the winning model)

Test accuracy **0.7029** (788 / 1121), macro-F1 **0.473**. Slightly higher than val (0.6938). Bootstrap 95% intervals (2000 resamples, seed 42) are in [`results/run2_intervals.json`](results/run2_intervals.json). Rebuild with `python3 src/eval_intervals.py --metadata /path/to/HAM10000_metadata.csv`.

| class | test recall | 95% CI | precision | support |
|---|---|---|---|---|
| `nv` | 0.758 | 0.729–0.788 | 0.982 | 811 |
| `mel` | 0.457 | 0.357–0.557 | 0.328 | 92 |
| `bcc` | 0.612 | 0.473–0.745 | 0.423 | 49 |
| `bkl` | 0.532 | 0.434–0.625 | 0.483 | 109 |
| `akiec` | 0.771 | 0.622–0.903 | 0.284 | 35 |
| `vasc` | 0.786 | 0.538–1.000 | 0.355 | 14 |
| `df` | 0.455 | 0.125–0.769 | 0.100 | 11 |

Accuracy 95% CI is 0.677–0.729. Macro-F1 95% CI is 0.428–0.514. `df` recall 0.455 on 11 images has interval 0.125–0.769, so that point estimate cannot carry a rare-class headline by itself.

`df` is still the weakest class on precision (when the model says `df` it is wrong 90% of the time). Test support for `df` and `vasc` is in the low double digits, so per-class numbers swing several percentage points per misclassification — quote them with support attached.

Label-quality slice on the same test predictions (`dx_type`):

| slice | n | accuracy | 95% CI | macro-F1 |
|---|---|---|---|---|
| `histo` | 462 | 0.439 | 0.394–0.483 | 0.390 |
| not `histo` | 659 | 0.888 | 0.862–0.910 | 0.361 |

The non-`histo` slice is mostly `nv` (610 / 659), which is why its accuracy is high and its macro-F1 is not. `histo` is a quality slice, not a second clinical test. `prepare_data.py` drops 2545 extra views (`drop_duplicates(lesion_id)`), so one lesion never sits in two folds.

### Calibration

ECE (10 bins) **= 0.0883**. Mean confidence 0.6204, mean accuracy 0.7029 — the model is **underconfident** on average. Temperature scaling on the val set learned `T` = 0.8320 and lowered test ECE to 0.0560. The class weighting that raised minority-class recall also spread probability mass across classes, lowering the max-softmax confidence per prediction without changing the argmax.

That published `T` was fit on the same val set used to pick the checkpoint. A later audit splits val in half (seed 42, n=560 / 560) and fits `T` on the calibration half only: `T` = 0.8698, test ECE 0.0883 → 0.0629, Brier 0.411 → 0.403. Accuracy stays 0.7029. One-vs-rest `nv` ECE stays high (0.259 → 0.241). On the `histo` test slice, top-1 ECE moves the wrong way (0.062 → 0.086). Details: [`results/run2_calibration_audit.json`](results/run2_calibration_audit.json). Temperature scaling helped the top-1 ECE headline more than the rare-class or histo slices.

![Reliability diagram](results/calibration_reliability.png)

The committed reliability diagram, test confusion matrix, and temperature-scaling figure were regenerated from the Space ONNX evaluation that matches this frozen checkpoint. The frozen numbers above are the ones in `run2_metrics.json`.

0.088 is large enough that a threshold on the raw softmax would be misleading. Temperature scaling does not change accuracy.

![Per-class reliability](results/calibration_classwise_reliability.png)

### Lighting robustness — Run 2 vs Run 3

Run 3 trains with aggressive lighting augmentation on top of Run 2's class weighting:

| Augmentation | Run 2 | Run 3 |
|---|---|---|
| ColorJitter brightness | 0.2 | 0.5 |
| ColorJitter contrast | 0.2 | 0.5 |
| ColorJitter saturation | 0.2 | 0.4 |
| ColorJitter hue | — | 0.1 |
| RandomAutocontrast | — | p=0.3 |
| RandomEqualize | — | p=0.2 |
| GaussianBlur | — | σ=0.1–1.5 |

`brightness=0.5` means the model sees images at 50–150% of original exposure during training.

The old tertile chart is still in [notebooks/04-lighting-robustness.ipynb](notebooks/04-lighting-robustness.ipynb) and `results/lighting_robustness_comparison.png`. Frozen Run 2 gap is **0.037**. Saved Run 3 gap is **0.118** and test accuracy **0.6566**. `results/v3/best_model.pt` is missing, so Run 3 was not re-scored. That saved result stays in the table as the augmentation run that made the tertile gap worse.

A paired test on the same 1121 test photos, scored from the frozen Run 2 model, is in [`results/run2_lighting_paired.json`](results/run2_lighting_paired.json). Drop is perturbed accuracy minus clean accuracy.

| shift | accuracy | paired drop |
|---|---|---|
| clean | 0.7029 | 0 |
| brightness 0.7 | 0.6949 | −0.008 |
| brightness 1.3 | 0.5798 | −0.123 |
| gamma 0.7 | 0.6851 | −0.018 |
| gamma 1.4 | 0.7012 | −0.002 |
| warm (R 1.12, B 0.88) | 0.7618 | +0.059 |
| cool (R 0.88, B 1.12) | 0.6360 | −0.067 |

CLAHE on the clean images drops accuracy to 0.5789. Brightness TTA (0.7 / 1.0 / 1.3) raises accuracy to 0.7181 and raises ECE to 0.165. These photometric shifts are not a bedside lighting study.

![Paired lighting drop](results/lighting_paired_drop.png)

---

### Metadata tables and brightness proxies (not Fitzpatrick)

HAM10000 ships `age`, `sex`, and `localization`. It does not ship Fitzpatrick labels. This is not a neonatal audit. Rebuild with `python3 src/eval_fairness.py --metadata /path/to/HAM10000_metadata.csv`. Full tables: [`results/run2_fairness_metadata.json`](results/run2_fairness_metadata.json) and [notebooks/06-fairness-metadata.ipynb](notebooks/06-fairness-metadata.ipynb). Missing values are counted: age 9, sex 7, localization 32 on the 1121 test images.

| group | n | accuracy | 95% CI |
|---|---|---|---|
| female | 501 | 0.735 | 0.699–0.774 |
| male | 613 | 0.677 | 0.639–0.716 |
| age <40 | 192 | 0.672 | 0.604–0.734 |
| age 40–60 | 639 | 0.772 | 0.737–0.804 |
| age >60 | 281 | 0.566 | 0.505–0.623 |
| localization face | 73 | 0.466 | 0.363–0.575 |
| localization trunk | 192 | 0.870 | 0.823–0.917 |

The >60 band and the face slice are weaker than the headline accuracy. Face `nv` support is 9, so that row is a site mix, not a skin-tone result.

### Skin-tone fairness (brightness proxy — see caveats)

| brightness bin | accuracy | mean confidence | n |
|---|---|---|---|
| dark | 0.714 | 0.603 | 374 |
| medium | 0.716 | 0.644 | 373 |
| light | 0.679 | 0.615 | 374 |

3.7pp gap between best (medium) and worst (light) bins. Counterintuitive on the surface, but in HAM10000 brightness mostly tracks **lesion color** (high-contrast lesions against pale skin tend to fall in the "light" bin), not patient skin tone. So this is the technique demo, not a finding: the analysis pipeline works, the proxy is too weak to draw conclusions about real skin-tone bias. A real audit needs Fitzpatrick-labeled neonatal data.

A second measurement uses mean luminance on the outer 12% of the frame (a skin-ring proxy). Dark 0.639, medium 0.724, light 0.746, gap **0.107**. The dark ring is now the weakest bin. Dermoscopy crops can still exclude most surrounding skin, so this is also not a Fitzpatrick result.

![Per-tone recall](results/fairness_recall_by_tone.png)

### ONNX, preprocess, and INT8

The public Space ONNX rebuilds the frozen test accuracy 0.7029. Dynamic INT8 shrinks that file from 94 MB to 24 MB. On this CPU, INT8 accuracy was 0.709 and macro-F1 fell to 0.359, with argmax disagreement on 387 / 1121 images. Details: [deployment.md](deployment.md). PyTorch export and parity stay blocked while the hashed `.pt` is unpublished.

### Macro-F1 selection and backbone ablation

The frozen Run 2 snapshot stays the baseline: test accuracy **0.7029**, macro-F1 **0.4732**, selected by val accuracy. A new class-weighted frozen ResNet50 retrain selected the checkpoint by validation macro-F1 (best val macro-F1 0.434 at epoch 3). Held-out test, scored once after selection: accuracy **0.687** (95% CI 0.661–0.713), macro-F1 **0.443** (95% CI 0.399–0.484), `df` recall **0.182** on 11 images, `vasc` recall **0.929** on 14 images. This retrain did not beat the frozen snapshot. Details: [`results/ablation/ablation_table.json`](results/ablation/ablation_table.json).

A 5-epoch last-block or EfficientNet run could not finish on this CPU: batch time was about 30–40 seconds. The comparable rows therefore use 1 epoch, seed 42, and the same class weights. Frozen ResNet50, 1 epoch: test accuracy **0.644** (95% CI 0.616–0.673), macro-F1 **0.376** (95% CI 0.334–0.415), `df` recall **0.000** on 11 images, `vasc` recall **0.571** on 14 images. Last-block ResNet50, 1 epoch: test accuracy **0.592** (95% CI 0.565–0.620), macro-F1 **0.433** (95% CI 0.388–0.471), `df` recall **0.182**, `vasc` recall **0.643**. Frozen EfficientNet-B0, 1 epoch: test accuracy **0.660** (95% CI 0.632–0.687), macro-F1 **0.425** (95% CI 0.379–0.468), `df` recall **0.091**, `vasc` recall **0.786**. None of these rows beat the frozen 0.7029 snapshot. The 5-epoch frozen ResNet50 retrain stays in the table as a separate budget. Grad-CAM on that retrain's `df`→`nv` and `mel`→`nv` errors is in [`results/ablation/gradcam_df_mel_to_nv.png`](results/ablation/gradcam_df_mel_to_nv.png). Heat lands on hair and lesion edges as well as the lesion.

![Grad-CAM df to nv and mel to nv](results/ablation/gradcam_df_mel_to_nv.png)

## Limitations

- HAM10000 is **adult dermoscopy imagery**, not **neonatal jaundice**. Visual cues overlap (skin tone, pigmentation, color gradients), but the clinical task is different. A model trained here cannot be used clinically.
- HAM10000 ships no Fitzpatrick skin tone labels, so the fairness notebook uses a brightness proxy that mostly tracks lesion color rather than patient skin tone. The pipeline is the right pipeline; the proxy is weak.
- ECE of 0.088 means the probabilities are not ready to threshold. The notebook measures calibration; temperature scaling is the recalibration step.
- Per-class support on `df` (11) and `vasc` (14) is too small to read those numbers with much confidence.
- The lighting robustness benchmark (Run 3) uses the same brightness-proxy tertiles as the fairness audit. In HAM10000 this mostly tracks lesion color rather than ambient light. The technique is right; measuring it on neonatal data captured under varied lighting is the real validation.

## Structure

```
kramer-classifier/
├── README.md                       (this file)
├── NOTES.md                        (data download + setup)
├── EXPERIMENT_LOG.md               (Run 1–3, temperature scaling, retired snapshots)
├── requirements.txt
├── data/                           (gitignored)
│   ├── train/  val/  test/
├── notebooks/
│   ├── 00-demo.ipynb               short walkthrough (start here)
│   ├── 01-eda.ipynb                done
│   ├── 02-baseline-resnet.ipynb    done (Run 1 + Run 2)
│   ├── 03-skin-tone-fairness.ipynb done (test eval + calibration + fairness)
│   ├── 04-lighting-robustness.ipynb Run 3 training + brightness-bin comparison
│   ├── 05-temperature-scaling.ipynb post-hoc calibration, learns scalar T on val set
│   └── 06-fairness-metadata.ipynb   age, sex, localization, and skin-ring luminance
├── space/                          repo copy of the Space front-end
├── src/
│   ├── prepare_data.py             stratified split
│   ├── data.py                     dataloaders + augmentation
│   ├── model.py                    ResNet50 with frozen backbone
│   ├── train.py                    training loop
│   ├── evaluate.py                 metrics, confusion matrix
│   ├── eval_run2.py                one-command frozen Run 2 eval
│   ├── eval_intervals.py           bootstrap CIs and dx_type slices
│   ├── score_cache.py              cache val/test logits for later audits
│   ├── eval_calibration.py         calibration split, Brier, classwise ECE
│   ├── eval_lighting.py            paired lighting, CLAHE, and TTA
│   ├── eval_fairness.py            metadata tables and skin-ring luminance
│   ├── train_macro_f1.py           class-weighted trainer, select by val macro-F1
│   ├── run_ablation.py             one backbone ablation; frozen Run 2 stays baseline
│   ├── export_onnx.py              FP32 ONNX export from the hashed .pt
│   ├── eval_onnx_parity.py         PyTorch vs ONNX parity
│   ├── quantize_int8.py            dynamic INT8 size, latency, accuracy, ECE
│   └── check_preprocess.py         torchvision vs Space preprocess.js
└── results/
    ├── v1_training_curves.png
    ├── v1_confusion_matrix.png
    ├── v2_confusion_matrix.png
    ├── run2_metrics.json            (frozen Run 2 snapshot)
    ├── run2_intervals.json          (bootstrap CIs and histo slice)
    ├── run2_calibration_audit.json  (T on a split not used to pick the checkpoint)
    ├── calibration_classwise_reliability.png
    ├── run2_lighting_paired.json    (same-photo lighting shifts)
    ├── lighting_paired_drop.png
    ├── run2_fairness_metadata.json  (age, sex, localization, skin-ring)
    ├── run2_preprocess_parity.json  (torchvision vs preprocess.js)
    ├── run2_onnx_parity.json        (blocked until the hashed .pt is present)
    ├── v2/best_model.pt             (gitignored Run 2 checkpoint)
    ├── v3/best_model.pt             (Run 3 checkpoint, after running notebook 04)
    ├── comparison.png
    └── lighting_robustness_comparison.png  (Run 2 vs Run 3 brightness-bin chart)
```

## What's next

- [x] Held-out test-set evaluation on Run 2 (the winning model)
- [x] Reliability diagram + ECE for calibration
- [x] Skin-tone fairness notebook — brightness-binned per-class recall
- [x] Lighting robustness — Run 3 with aggressive augmentation, brightness-bin comparison
- [x] Final README pass with test-set numbers
- [x] 10-minute demo notebook — [notebooks/00-demo.ipynb](notebooks/00-demo.ipynb)
- [x] Temperature-scaling recalibration — [notebooks/05-temperature-scaling.ipynb](notebooks/05-temperature-scaling.ipynb)

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt           # this requirements.txt is pinned
# follow NOTES.md to download HAM10000 and run src/prepare_data.py
python3 src/eval_run2.py                  # rebuild frozen test metrics
jupyter lab notebooks/
```

`eval_run2.py` uses the hashed `.pt` when it is present. Otherwise it downloads the public Space ONNX. The `.pt` is gitignored and is not published from this repo. Run 3 weights are also missing; notebook 04 keeps the saved Run 3 numbers.

Walkthrough order: [00-demo](notebooks/00-demo.ipynb) → 01 → 02 → 03 → 04 → 05. Experiment history: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

## How this project was validated

- Frozen test metrics can be rebuilt from a clone with `python3 src/eval_run2.py` after the HAM10000 split. The public artifact is the Space ONNX. The hashed `.pt` is gitignored and unpublished.
- Test-set accuracy: 70.3% on the class-weighted model (Run 2), with full per-class breakdown in Results above
- Limitations explicitly stated: dataset mismatch (adult dermoscopy vs. neonatal jaundice), proxy fairness metric, ECE of 0.088
- Fairness audit present with honest framing about what HAM10000 can and cannot tell us about skin-tone bias in neonates
