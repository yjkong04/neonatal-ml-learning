---
title: HAM10000 7-class learning demo
emoji: 🩺
colorFrom: indigo
colorTo: yellow
sdk: static
pinned: false
license: mit
short_description: Browser-based HAM10000 7-class learning demo with audits
---

# HAM10000 7-class learning demo

This is a 7-class HAM10000 dermoscopy learning demo. The Kramer name refers to the Kramer dermal zones for neonatal jaundice (Kramer 1969). This Space does not score jaundice photos.

**This is a learning and engineering demo, not a clinical tool.** It predicts one of 7 HAM10000 lesion types on adult dermoscopy, and it says nothing about real neonatal jaundice or neonatal skin tone.

This is a static Space: the class-weighted ResNet50 (Run 2) is exported to ONNX and runs in the visitor's browser with ONNX Runtime Web (WebAssembly). Images are never uploaded to a server.

The live Hub page is unchanged until a deploy with a write token. This folder is the repo copy of that page.

## What the demo shows

- **Live Classifier**: upload a dermoscopy image or click one of 7 HAM10000 examples. Each example is labeled with the true class in words. After a run, the page shows expected vs predicted. Probabilities are calibrated with temperature scaling (`softmax(logits / T)`, T = 0.8320).
- **Calibration Audit (0.088 ECE)**: reliability diagrams before and after temperature scaling. Temperature scaling lowered test ECE from 0.0883 to 0.0560.
- **Brightness tertiles (not skin tone)**: a brightness-tertile proxy (Run 2 bin accuracies: dark 0.714, medium 0.716, light 0.679, gap 0.037) and a lighting-augmentation comparison.
- **Class weighting and rare-class recall**: class weighting lowered validation accuracy and raised minority-class recall. Held-out test accuracy is 70.29% and macro-F1 is 0.473.

## Source

Code, notebooks, and full results:
[github.com/yjkong04/neonatal-ml-learning](https://github.com/yjkong04/neonatal-ml-learning)
(see `projects/kramer-classifier/`).

License: MIT.
