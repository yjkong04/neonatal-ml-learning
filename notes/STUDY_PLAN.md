# Data Science Study Plan

**Author:** Yejin Kong
**Started:** April 2026
**Last revised:** December 2026. Employer-specific notes removed.
**Goal:** Build ML and data science skills for applied work on clinical signals at a healthtech company. The same skills transfer to broader ML engineering roles.

---

## Status

- ✅ McKinney Chapter 4 (NumPy)
- ✅ McKinney Chapter 5 (pandas intro)
- ✅ Kramer classifier — done, demoed, landed the tech team role
- ✅ EMG fatigue detector — synthetic pipeline + 1D CNN + concept bottleneck done
- 🚧 ECG arrhythmia classifier — data loading started (PhysioNet 2017)
- ⏸️ McKinney Chapters 8, 10, 11 (wrangling, groupby, time series) — queued
- 📖 AI Engineering (Chip Huyen) — reading in parallel
- 📐 Math foundations (probability, linear algebra, calculus) — parallel track, see below

---

## What to work on next

The Kramer classifier is the finished project. Later study, if it happens, is optional and has no deadline:

1. **Serve Kramer.** `deploy/` already has a FastAPI app, a Dockerfile, and a Fly config. There is no public URL.
2. **Quantize and measure.** ONNX export, integer quantization, and a latency/size/accuracy comparison against FP32. This is the applied version of AI Engineering Ch. 9.
3. **A small fusion notebook.** Kramer, the EMG fatigue model, and a synthetic tabular score, combined with late fusion, calibration, and SHAP. Public or synthetic inputs only.
4. **AI Engineering Ch. 9 and 10.** Read them against the Kramer training and deploy code.

Items that are parked are listed under "What to deprioritize" below. They are not deleted.

---

## Why this plan looks the way it does

Clinical ML on public data is a good way to practice the same skills as applied work on clinical signals: images, waveforms, and how to combine them. This plan is not a description of any product.

Four skill areas, in order:

1. **Foundations:** Python, pandas, NumPy, time-series indexing
2. **Image CNNs:** photos and transfer learning, practiced on HAM10000
3. **1D signal CNNs:** cardiac and respiratory waveforms on public datasets
4. **Fusion and calibration:** combining model outputs and checking that a probability means what it says

Audio ML is folded in as a shorter side-phase (mel-spectrograms → 2D CNN, technique-adjacent to image CNNs).

---

## Textbooks and reading strategy

### *Python for Data Analysis* — McKinney
**How to read it:** Not cover-to-cover. Use it as a reference and pull chapters when you need them.
- Ch. 4, 5 — done
- Ch. 6 (data loading), 7 (cleaning) — skim, pull what's relevant to active project
- Ch. 8 (wrangling), 10 (groupby), 11 (time series) — read these carefully, they matter for signal work
- Skip Ch. 12-14 (modeling chapters) — that's what PyTorch and fast.ai are for

### *AI Engineering* — Chip Huyen
**How to read it:** Not linear. Hit the high-priority chapters first, then fill in context chapters, skim the rest. The book is written through an LLM/foundation model lens — you'll need to mentally translate concepts to the CNN + edge AI context of my applied ML work.

**Notes format:** Markdown files in `notebooks/reading-notes/ai-engineering/` — concepts and applied ML connections in plain text, code snippets in fenced blocks where relevant (Ch. 9 has hands-on content; most other chapters are conceptual). Think reading journal, not coding workbook.

**Read fully (high priority):**
- **Ch. 3** — Evaluation Methodology (how to know if a model is any good — most transferable skill in the book)
- **Ch. 4** — Evaluate AI Systems (building an eval pipeline, model selection)
- **Ch. 8** — Dataset Engineering (data curation, augmentation, synthesis — directly relevant to building CNN training sets)
- **Ch. 9:** Inference Optimization (quantization, model compression, latency). Useful for any model that has to run on a small machine.
- **Ch. 10:** AI Engineering Architecture (production systems, monitoring, pipelines). Useful background for the FastAPI scaffold in `deploy/`.

**Read for context:**
- **Ch. 2** — Understanding Foundation Models (architecture, post-training, quantization basics — builds vocabulary)
- **Ch. 7** — Finetuning (memory math, LoRA, quantization deep-dive — relevant when CNNs move to production)

**Skim:**
- **Ch. 5** — Prompt Engineering (not on critical path)
- **Ch. 6** — RAG and Agents (not on critical path)

**Suggested reading order:** Ch. 3 → 4 → 8 → 9 → 10, then 2 and 7 for context.

**Key question for each chapter:** How does this apply to my applied ML work?

### *TinyML* — Pete Warden & Daniel Situnayake
**How to read it:** Front-load the concept chapters, skim the Arduino-specific examples.
- **Read fully:** Ch. 1-2 (why small models matter), the quantization and model optimization chapters, the deployment pipeline
- **Skim:** "hello world" intro examples if you already have ML foundations
- **Skip:** Chapters tied to specific microcontroller boards you don't use
- **Key idea:** how do models get small enough to run on a limited machine? What tradeoffs does quantization make?

### *Interpretable Machine Learning* — Christoph Molnar (free: christophm.github.io)
**How to read it:** Skip to the methods you're actively using, don't read linearly.
- **Read when you reach Phase 5:** SHAP (shapley values chapter is the most important), LIME, partial dependence plots, feature importance
- **Read now if relevant:** the introduction chapters on why interpretability matters in high-stakes domains — directly applicable to clinical AI
- **Skip:** counterfactual explanation chapters until you need them
- **Key idea:** clinical models need to be explainable. Every output the fusion engine generates needs a "why."

### *Hands-On Machine Learning* — Aurélien Géron (reference, not primary)
**How to read it:** Use as a reference when you need a clear technical explanation of something. Don't read linearly.
- **Pull when needed in Phase 2:** Ch. 14 (CNNs) — clearest technical walkthrough of convolution, pooling, architecture
- **Pull when needed in Phase 3:** Ch. 15 (RNNs/sequences) — relevant for time-series signal work
- **Pull when needed in Phase 5:** Calibration and ensemble chapters

---

## Math foundations (parallel track)

Not a phase — runs alongside whatever phase is active, the same way the AI Engineering reading does. The gap this closes is conceptual fluency, not derivation: can you explain probability-vs-likelihood, bias-variance, or what an eigenvector is to a teammate without notes.

- **Probability & Bayesian inference** — the heavy lift, and it's the same ground as Stage 1.1 above: MLE, Bayes/base rates, distributions, bias-variance. Maps directly to calibrated probability outputs in my applied ML work and to why `P(sepsis) = 0.73` needs to mean what it says.
- **Linear algebra** — conceptual only (3Blue1Brown level). Matrix multiplication as a transformation, eigenvectors/eigenvalues, and the one sentence that matters: PCA finds the directions of maximum variance via the eigenvectors of the covariance matrix. Relevant once Phase 5 fusion/SHAP work needs it.
- **Calculus** — touch-up only (gradients, chain rule → backprop, convex vs. non-convex). Relevant once Phase 2 hits raw PyTorch training loops.

**Cadence:** one StatQuest video or 3Blue1Brown segment a week, plus just-in-time lookups whenever a phase's build work surfaces a concept that's still shaky — don't pre-learn all of it up front.

**Ranked for interview value (job-search lens):**
1. Linear algebra intuition for attention/embeddings — current weakest gap based on what's actually in the repo
2. Probability + calibration math — already demonstrated (Kramer ECE 0.083 in the README is the proof; Stage 1.1 sprint caps here, see "What to deprioritize")
3. Basic optimization (gradients, chain rule → backprop) — light touch only

Cap at ~3-4 hrs/week background — this is not the bottleneck for fall applications, the deployment and fusion-demo work is.

Full day-by-day sprint, video links, and practice problems: [resources/math_study_plan.md](resources/math_study_plan.md)

---

## Phase 1 — Foundations (Weeks 1–3)

**Goal:** Comfortable with Python, NumPy, pandas. Specifically time-series indexing — every clinical signal modality is timestamped.

### Resources
- *Python for Data Analysis* (McKinney) — Ch. 8, 10, 11 are the priority
- fast.ai Lesson 1 as a parallel warm-up (trains a pet classifier in 20 min)

### Checkpoints
- Ch. 4 (NumPy) ✅
- Ch. 5 (pandas intro) ✅
- Ch. 8 (wrangling: join, combine, reshape)
- Ch. 10 (groupby aggregation)
- Ch. 11 (time series) — most important chapter in McKinney for this work

### Deliverables
- Notebook: NumPy basics ✅
- Notebook: pandas fundamentals ✅
- Notebook: rolling-window HRV from R-R intervals
- Notebook: time-series indexing on synthetic vitals

---

## Phase 2 — Image CNNs (Weeks 4–7)

**Goal:** Train and fine-tune image classification models. Understand the full training loop in raw PyTorch (not just the fast.ai wrapper).

### Why this phase anchors many production models
A lot of clinical photo tasks are the same kind of problem: 2D classification with a pretrained backbone (ResNet, EfficientNet) and a new head. Kramer is the worked example.

### Resources
- fast.ai *Practical Deep Learning for Coders* — Lessons 1–4
- PyTorch official tutorials (Image Classification, Transfer Learning)
- *Hands-On ML* Ch. 14 (CNNs) — pull when you need a clear architecture explanation

### Checkpoints
- fast.ai Lesson 1 (pets classifier)
- fast.ai Lesson 2 (augmentation, training loop)
- fast.ai Lessons 3-4 (deeper understanding)
- Redo Kramer in raw PyTorch — no fast.ai wrapper

### Public datasets
- ISIC Archive (skin lesions) — used for Kramer
- ImageNet pretrained weights via `torchvision.models`

### Deliverables
- **Portfolio project: Kramer classifier** ✅ — 72.4% test acc, ECE 0.083, fairness + calibration
- Notebook: raw PyTorch image classifier (post-sprint deepening)
- Notebook: data augmentation experiments

---

## Phase 2b — Serve Kramer

**Goal:** The notebook is done. `deploy/` is a FastAPI and Docker scaffold for it. Serving it publicly is optional and not scheduled.

### What exists
- `deploy/` wraps inference in FastAPI (upload an image, get a class probability)
- Dockerfile and a Fly config are in that folder
- There is no public URL, and none is promised

### If this gets picked up later
- Deploy the existing container somewhere, or leave it as a local demo
- A small UI is optional. The notebooks already show calibration and the brightness proxy.

---

## Phase 2c — Quantization & Edge Benchmarking (NEW)

**Goal:** Show the steps after `model.fit()`: export, quantize, and measure latency, size, and accuracy against FP32. This is AI Engineering Ch. 9 applied to Kramer.

### Checkpoints
- ONNX export of the Kramer model
- INT8 quantization via ONNX Runtime (or TensorRT if a CUDA box is available)
- Benchmark: latency, model size, accuracy delta vs. FP32

### Deliverables
- `deployment.md` with benchmark numbers
- Short notebook

---

## Phase 3 — 1D signal CNNs (Weeks 8–11)

**Status: parked until after fall applications** — see job-search pivot above. EMG fatigue (Phase 3-adjacent, already done) feeds Phase 5-lite instead; ECG arrhythmia specifically is low marginal signal next to the fusion demo.

**Goal:** Train models on biomedical time-series. Foundation for cardiac and respiratory waveform work.

### Resources
- PhysioNet `wfdb` library documentation
- *Hands-On ML* Ch. 15 (sequences) — pull for signal architecture reference
- Research papers from PhysioNet/Computing in Cardiology challenges

### Checkpoints
- **Week 8:** Signal processing — FFT, STFT, filtering, R-peak detection
- **Week 9:** 1D convolutions in PyTorch; ECG arrhythmia on PhysioNet 2017
- **Week 10:** Spectrogram → 2D CNN; compare to pure 1D CNN
- **Week 11:** HRV feature engineering (SDNN, RMSSD, pNN50, frequency-domain)

### Public datasets
- PhysioNet/CinC 2017 — AF detection (anchor for this phase)
- PTB-XL — large public ECG benchmark
- MIT-BIH Arrhythmia Database

### Deliverables
- Notebook: ECG signal processing from scratch
- Notebook: 1D CNN for AF detection
- Notebook: spectrogram + 2D CNN comparison
- **Portfolio project: ECG arrhythmia classifier**

---

## Phase 4 — Audio ML (Weeks 12–13)

**Status: parked until after fall applications** — too far from the deployment/fusion story that's the current priority. See job-search pivot above.

**Goal:** Audio classification via spectrograms. Foundations for cry and respiratory-sound classifiers.

### Resources
- `librosa` library tutorials
- Valerio Velardo's "Deep Learning for Audio" YouTube series

### Checkpoints
- **Week 12:** Audio fundamentals — sampling, mel-spectrograms, MFCCs, augmentation
- **Week 13:** CNN classifier on ESC-50 or UrbanSound8K

### Public datasets
- ESC-50 (technique practice)
- Donate-a-Cry corpus (infant cry)
- ICBHI 2017 (respiratory sounds)

---

## Phase 5-lite — Vertical-Slice Multi-Modal Demo (NEW, ships before the full Phase 5 capstone)

**Goal:** Ship the multi-modal fusion story now, in weeks, not at Week 16. Almost no early-career applicant has built a multi-modal clinical fusion demo — this is where the real differentiation lives.

### Approach
Late fusion of pieces already built:
- Kramer (image CNN) — done
- EMG fatigue (1D signal CNN) — done
- A synthetic tabular score (a few threshold rules, not a trained model)

→ calibrated probability → SHAP attribution on a synthetic patient.

### Deliverables
- Notebook: late fusion + calibration + SHAP demo
- Short write-up framing this as "the vertical slice that ships now; the full sepsis system below is the Week-16 version"

---

## Phase 5 — Fusion & calibration (Weeks 14–16, full capstone — after fall applications)

**Goal:** Combine specialist outputs into calibrated multi-modal predictions. The layer that separates "person who trains CNNs" from "person who builds clinical decision systems."

### Resources
- *Interpretable Machine Learning* (Molnar) — SHAP and feature importance chapters
- scikit-learn calibration documentation
- Pranav Rajpurkar's *AI for Medical Diagnosis* (Coursera)
- Selected papers (see reading-list.md)

### Topics
- Probability calibration (Platt scaling, isotonic regression, Brier score, ECE)
- Fusion strategies (weighted Bayesian, stacking, late fusion, attention)
- Class imbalance (focal loss, SMOTE, threshold tuning)
- Explainability (SHAP, attention maps, saliency)
- Fairness (subgroup analysis: Fitzpatrick, GA, sex, ethnicity per IEEE 2801)
- Temporal validation (time-series CV, patient-level holdout)

### Deliverables
- Notebook: probability calibration walkthrough
- Notebook: SHAP-based explanations
- Notebook: subgroup fairness analysis
- **Anchor project: multi-modal sepsis early-warning system**

---

## Anchor project

**Multi-modal neonatal sepsis early-warning system.** Fuses HRV trend (1D ECG CNN) + temperature variance (tabular) + movement quality (video CNN), with calibrated probability outputs and demographic subgroup fairness analysis. Validated on PhysioNet 2019 Sepsis Challenge data.

Hits every major skill in this plan in one project: 1D CNNs, classical feature engineering, video CNNs, fusion, calibration, SHAP, time-series validation, and fairness analysis.

---

## Required reading (papers)

See [resources/reading-list.md](resources/reading-list.md) for full list. Priority reads:

- **Reyna et al. 2020** — PhysioNet/CinC 2019 Sepsis Challenge
- **Moorman et al. 2011** — Original HeRO score paper
- **Esteva et al. 2017** — *Nature* dermatology CNN paper
- **Kramer 1969** — Original Kramer staging reference

---

## What to deprioritize

- Kaggle competitions on housing/Titanic — low learning-per-hour
- NLP, RL, recommenders — not on critical path
- Goodfellow textbook cover-to-cover — reference only
- Hyperparameter tuning before model architecture is right
- Building from scratch when transfer learning works

**Added for the fall-applications timeline:**
- ECG arrhythmia from scratch — generic PhysioNet project, every ML applicant has one, low marginal signal next to the fusion demo. Parked, not deleted — `projects/ecg-arrhythmia/` scaffolding stays.
- Phase 4 — Audio ML — too far from the deployment/fusion story. Parked until after fall applications.
- McKinney Ch. 8/10/11 cover-to-cover — pull just-in-time for the Phase 5-lite demo, don't pre-read.
- Stage 1.1 probability sprint — cap at "can explain to a teammate without notes" (the bar already set for this track). Don't let it become a hiding-in-prep activity.
- Neuro-symbolic methods, offline RL, federated learning, and causal graphs. Interesting, and not required for the projects in this repo.

---

## Progress markers

**Optional follow-ups (no dates):**
- Serve the Kramer model from `deploy/` if a public URL is actually useful
- Integer quantization notes, if Ch. 9 gets a hands-on pass
- A short fusion notebook using Kramer, EMG fatigue, and synthetic tabular inputs

**Original curriculum markers (Phase 3/4 portions now parked, see "What to deprioritize"):**
- **End of Week 3:** Can load a CSV of vitals, resample to 1Hz, compute rolling HRV features, plot
- **End of Week 7:** Raw PyTorch image classifier (Kramer redone without fast.ai)
- **End of Week 11:** ECG arrhythmia classifier on PhysioNet 2017 — parked
- **End of Week 13:** Audio classifier — parked
- **End of Week 16:** Multi-modal sepsis early-warning system (full capstone, post fall-applications version of Phase 5-lite)

---

## Transferable signal for big tech

- *Trained a HAM10000 skin-lesion classifier with transfer learning, class weighting, a calibration check, and a brightness-proxy audit, and stated why it is not a clinical jaundice model.*
- *Built a multi-modal early sepsis warning system fusing physiological time-series and computer vision, with calibrated probability outputs and demographic fairness analysis, validated against PhysioNet open data.*
- *Designed an evaluation framework with subgroup fairness metrics, calibration analysis, and SHAP-based explainability for clinical ML models.*

Underlying tooling (PyTorch, scikit-learn, SHAP, pandas) is identical to general ML roles. Medical AI is a premium specialization, not a narrowing.

---
