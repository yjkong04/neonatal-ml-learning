# Experiment log

This is a 7-class HAM10000 dermoscopy learning demo. The Kramer name is context for why the repo folder is called `kramer-classifier`; the trained model predicts HAM10000 lesion types.

Frozen Run 2 numbers live in [`results/run2_metrics.json`](results/run2_metrics.json). A metric without a checkpoint hash is not a result.

| Experiment | What changed | What the number did | What it means |
|---|---|---|---|
| Run 1 | Frozen ResNet50, unweighted cross-entropy, checkpoint picked by val accuracy | Notebook 02 best val accuracy **0.8009**. Val report: `nv` recall 0.95, `df` recall 0.18 (support 11), `vasc` recall 0.20 (support 15), `mel` recall 0.22. Older tables quoted 0.7964 / `vasc` 0.07; those figures do not match the saved notebook 02 report. | High accuracy came from predicting the majority class. Minority recall stayed near the failure floor. That is the result that motivated class weighting. |
| Run 2 | Same data and architecture. Class-weighted loss. Checkpoint still picked by val accuracy. | Best val accuracy **0.6937** (frozen JSON 0.6938). Held-out test accuracy **0.7029** (788 / 1121), macro-F1 **0.4732**. Test `df` recall 0.455 and precision **0.100** on 11 images. Checkpoint SHA-256 `c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9`. | Accuracy fell because the model stopped using the `nv` shortcut. Macro-F1 is the more honest headline. A `df` prediction is usually wrong. Val `df` recall 0.64 and test `df` recall 0.455 can both be true: each split has about 11 `df` images, so one extra miss moves recall by about 9 points. |
| Run 3 | Same class weighting as Run 2. Stronger lighting augmentation only. | Saved notebook 04 result: test accuracy **0.6566**, brightness-bin gap **0.118** (Run 2 gap **0.037**). Bins: dark 0.701, medium 0.686, light 0.583. `results/v3/best_model.pt` is missing, so these Run 3 numbers are the saved notebook outputs, not a rescore. A later paired test on the same frozen Run 2 photos drops accuracy by 0.123 at brightness 1.3 and by 0.124 with CLAHE. | The intended lighting fix made the old tertile gap worse and dropped accuracy. That is a negative result. Brightness tertiles also track lesion color. The paired test is the measurement Run 3 never actually ran: the same photo, shifted. |
| Temperature scaling | Learn one scalar `T` on the validation set. Weights stay frozen. | `T` **0.8320**. Test ECE **0.0883 → 0.0560**. Test accuracy stayed **0.7029**. Mean confidence 0.6204 → 0.6692. A later audit fit `T` **0.8698** on a val half that was not the selection split: test ECE **0.0883 → 0.0629**. | Probabilities moved. The argmax did not. Top-1 ECE is not a rare-class calibration report. One-vs-rest `nv` ECE stayed about 0.24 after the audit `T`. On the `histo` slice, top-1 ECE got worse. |
| Snapshot history | Same Run 2 path, different published numbers | First notebook 03 commit: test **0.7244**, ECE **0.0833**. Later notebooks 04–05 saved outputs: test **0.7136**, macro-F1 **0.453**, ECE **0.0690**, `T` **0.8363**. Frozen snapshot: **0.7029 / 0.4732 / 0.0883 / T 0.8320**. | The older snapshots are retired. A quoted accuracy without the checkpoint hash cannot be checked. The laptop `best_model.pt` that hashes to `c8995f7a…ab91f9` is the file that produced 0.7029. |
| Macro-F1 retrain | Same class-weighted frozen ResNet50 setup. Checkpoint picked by val macro-F1, seed 42. | Best val macro-F1 **0.434** at epoch 3. Test accuracy **0.687**, macro-F1 **0.443**, `df` recall **0.182** (support 11), `vasc` recall **0.929** (support 14). | This retrain did not beat the frozen 0.7029 / 0.4732 baseline. Selecting by macro-F1 did not recover the published snapshot. |
| 1-epoch ablation | Same class weights and seed. CPU batch time about 30–40 seconds, so last-block and EfficientNet used 1 epoch. A matching 1-epoch frozen ResNet50 row is the comparison baseline for that budget. | Frozen ResNet50: test **0.644**, macro-F1 **0.376**, `df` recall **0.000**. Last-block: test **0.592**, macro-F1 **0.433**, `df` recall **0.182**. EfficientNet-B0: test **0.660**, macro-F1 **0.425**, `df` recall **0.091**. | None of the 1-epoch rows beat frozen 0.7029. Last-block raised macro-F1 versus the 1-epoch frozen probe and lost accuracy. One epoch is a short budget, especially for last-block unfreeze. |

## How to read the frozen Run 2 row

- Test accuracy 0.7029 is 788 correct of 1121. It is slightly above val 0.6938.
- Macro-F1 0.473 is lower than accuracy because rare classes still have weak F1 (`df` F1 0.164).
- `df` precision 0.100 means 1 of about 10 `df` predictions is correct.
- Raw ECE 0.0883 with mean confidence 0.620 and accuracy 0.703 means the model is underconfident on average.
- Brightness gap 0.037 is a full-frame luminance tertile gap, not a skin-tone finding.

## What a clone can rerun

`results/v2/best_model.pt` is gitignored and is not published as a download from this repo. The public Space `model.onnx` is published, SHA-256 `73a742d9661492730211a131436c00165256ebf277e4136a00df7326dce53feb`. `python3 src/eval_run2.py` scores that ONNX (or the hashed `.pt` if you have it) on the seed-42 test split and checks `run2_metrics.json`.

PyTorch vs ONNX argmax agreement stays `null` in the JSON until both hashed files are present on the same machine. Run 3 cannot be rescored until `results/v3/best_model.pt` is recovered.
