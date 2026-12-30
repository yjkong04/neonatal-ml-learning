# Kramer skin-lesion classifier

The main project in this repo is a transfer-learning classifier for the HAM10000 dermoscopy dataset (7 skin-lesion classes). It is a learning project. Public skin-lesion photos stand in for clinical skin-color work. The model is not a jaundice detector and it is not a clinical tool.

I do applied ML on clinical signals at a healthtech company. Everything committed here uses public datasets (PhysioNet, ISIC, Kaggle) or synthetic data. No employer data, code, or documents are included.

**Live interactive demo:** [Hugging Face Space — neonatal jaundice severity classifier](https://huggingface.co/spaces/yjkong04/neonatal-jaundice-severity-classifier) (browser ONNX inference; images stay on-device).

## Results

Held-out test accuracy is **70.3%** (0.7029, macro-F1 **0.473**) with a class-weighted ResNet50. These numbers are frozen in [`projects/kramer-classifier/results/run2_metrics.json`](projects/kramer-classifier/results/run2_metrics.json) against `results/v2/best_model.pt` SHA-256 `c8995f7ac3884ccdfafc23a8e030546f2b368a3cf10004d5f802dc4193ab91f9`. The older 0.7244 / 0.0833 and 0.7136 / 0.0690 snapshots are retired. An unweighted run scored higher validation accuracy (0.796) by mostly predicting the dominant class (`nv`, about 72% of training data). Class weighting lowered validation accuracy to 0.694 and raised minority-class recall (`df` 0.18 to 0.64, `vasc` 0.07 to 0.47 on the Run 2 validation report).

Expected calibration error on the test set is **0.0883** (10 bins). The class-weighted model is underconfident on average (mean confidence 0.620, mean accuracy 0.703). Temperature scaling is in notebook 05 (`T` = 0.8320). It changes the probabilities, not the accuracy.

A brightness-tertile audit (not a Fitzpatrick audit) shows a 3.7 percentage point accuracy gap between the best and worst bins. In HAM10000 that proxy mostly tracks lesion color, not patient skin tone.

Full tables, confusion matrices, and the lighting comparison: [`projects/kramer-classifier/`](projects/kramer-classifier/).

## Method

1. Stratified 70/15/15 split of HAM10000 (5229 train / 1120 val / 1121 test).
2. ResNet50 with a frozen backbone and a fine-tuned head.
3. Two training runs that differ only by class-weighted cross-entropy.
4. Held-out test metrics, a reliability diagram, and ECE.
5. Brightness-proxy bins, then a third run with stronger lighting augmentation, compared on the same bins.

The Kramer name refers to the Kramer dermal zones for neonatal jaundice (Kramer 1969). This repository does not train on jaundice photos. HAM10000 is adult dermoscopy. The shared piece is the training and evaluation pipeline (imbalance, calibration, a weak fairness proxy), not the clinical task.

## Limitations

- Adult dermoscopy is not neonatal skin, and it is not jaundice. The model cannot be used clinically.
- HAM10000 has no Fitzpatrick labels. The brightness proxy is too weak to support a skin-tone fairness claim.
- Rare classes have tiny test support (`df` 11, `vasc` 14), so those per-class numbers move a lot with a few errors.
- An ECE of 0.088 means the reported probabilities are not reliable enough to threshold. Temperature scaling does not fix the dataset mismatch.
- Lighting augmentation is scored with the same brightness proxy, so it does not prove robustness on real bedside photos.

## Rest of the repo

| Path | What it is |
|---|---|
| [`projects/kramer-classifier/`](projects/kramer-classifier/) | This project: code, notebooks, plots |
| [`projects/emg-fatigue/`](projects/emg-fatigue/) | Synthetic diaphragmatic EMG fatigue model |
| [`projects/ecg-arrhythmia/`](projects/ecg-arrhythmia/) | PhysioNet 2017 scaffold |
| [`projects/sepsis-early-warning/`](projects/sepsis-early-warning/) | Planned fusion exercise on public data |
| [`deploy/`](deploy/) | FastAPI and Docker scaffold for the Kramer model |
| [`notes/`](notes/) | Study plan and learning log |
| [`notebooks/`](notebooks/) | Coursework and textbook notes |
| [`resources/`](resources/) | Reading list, datasets, math plan |
| [`SETUP.md`](SETUP.md) | Environment setup |

## License

MIT. See [LICENSE](LICENSE).
