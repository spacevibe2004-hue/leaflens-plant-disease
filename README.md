# Plant Disease Classification — Classical ML Ensemble

> A classical machine-learning pipeline (KNN + SVM + Random Forest, weighted soft voting) for
> detecting plant leaf diseases, plus **LeafLens** — a Flask web app that shows the final diagnosis
> and how each model voted.

## Abstract

Automated plant disease detection from leaf images is critical for sustainable agriculture, yet most published systems suffer from a pronounced *lab-to-field performance gap*: models trained on controlled, high-quality PlantVillage images degrade significantly when evaluated on real field photographs such as those in PlantDoc. This project studies that gap with a fully classical machine-learning pipeline that combines robust image preprocessing, multi-family feature engineering (colour, texture, shape), mixed-dataset training with augmentation and field-image upweighting, and a weighted soft-voting ensemble. Three complementary classifiers — K-Nearest Neighbours (KNN), Support Vector Machine (SVM) and Random Forest (RF) — are tuned with 5-fold stratified GridSearchCV and fused into an ensemble whose weights are proportional to validation accuracy. The system classifies **5 classes** (Tomato Early Blight, Tomato Late Blight, Tomato Healthy, Corn Gray Leaf Spot, Potato Early Blight) using **5,447 images** (5,000 PlantVillage + 447 PlantDoc). On the full test set (818 images) the ensemble reaches **89.9 % accuracy**, the best of the four models. On the field-only subset (71 PlantDoc test images) accuracy falls to **45.1 %** for the ensemble and **49.3 %** for the best model (SVM), which quantifies the lab-to-field gap that remains. No deep learning is used: only scikit-learn, OpenCV and scikit-image.

---

## Table of Contents

- [Key Results](#key-results)
- [Objectives](#objectives)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [LeafLens Web Application](#leaflens-web-application)
- [Module Reference](#module-reference)
- [Expected Outputs](#expected-outputs)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Dependencies](#dependencies)

---

## Key Results

| Model | Full test set accuracy (818 imgs) | Field subset accuracy (71 imgs) | Lab-to-field drop |
|-------|:---:|:---:|:---:|
| KNN | 86.9 % | 28.2 % | 58.8 pts |
| Random Forest | 88.4 % | 36.6 % | 51.8 pts |
| SVM | 89.1 % | **49.3 %** | **39.8 pts** |
| **Ensemble** | **89.9 %** | 45.1 % | 44.8 pts |

- The ensemble is the most accurate model on the full test set.
- On real field photos every model drops sharply, so the lab-to-field gap is **reduced but not closed**. SVM is the strongest single model on field images.
- Tomato Late Blight is the hardest class on field images (ensemble recall 0.38; see [Results](#results)).

---

## Objectives

1. Build a reproducible, modular classical ML pipeline for multi-class plant disease classification.
2. Study the lab-to-field performance gap by training on both PlantVillage (lab) and PlantDoc (field) images and evaluating on the two separately.
3. Engineer discriminative features from colour, texture and shape that are robust to lighting and background variation.
4. Combine KNN, SVM and Random Forest into a weighted soft-voting ensemble and compare it with each individual model.
5. Produce evaluation plots (confusion matrices, per-class F1 charts, model comparison bar charts) and reports.
6. Provide a web interface (LeafLens) that demonstrates the trained models, including each model's individual prediction.

---

## Project Structure

```
plant-disease-classification/
│
├── data/
│   ├── plantvillage/              ← Lab images (one sub-folder per class)
│   │   ├── Corn_Gray_Leaf_Spot/
│   │   ├── Potato_Early_Blight/
│   │   ├── Tomato_Early_Blight/
│   │   ├── Tomato_Healthy/
│   │   └── Tomato_Late_Blight/
│   ├── plantdoc/                  ← Field images (same 5 class folders)
│   └── splits/                    ← Auto-generated splits and feature caches
│       ├── train.csv / val.csv / test.csv
│       └── train_features.npz / val_features.npz / test_features.npz
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           ← Colour constancy, CLAHE, leaf segmentation
│   ├── augmentation.py            ← Training-set image augmentation
│   ├── feature_extraction.py      ← Colour, texture and shape feature families
│   ├── models.py                  ← KNN / SVM / RF training + GridSearchCV
│   ├── ensemble.py                ← WeightedEnsembleClassifier
│   ├── evaluation.py              ← Metrics, plots, classification reports
│   ├── predict.py                 ← Loads saved models, predicts a single image
│   └── utils.py                   ← Data loading, splitting, caching, logging
│
├── leaflens_webapp/               ← LeafLens Flask web application
│   ├── app.py                     ← Flask server (routes, rate limiting, disease info)
│   ├── requirements.txt
│   ├── make_samples.py            ← Copies sample leaf photos into static/samples/
│   ├── robots.txt
│   ├── templates/                 ← index.html, results.html, about.html
│   ├── static/
│   │   ├── css/style.css          ← Interface design
│   │   ├── js/main.js             ← Upload, prediction, voting table, samples
│   │   ├── samples/               ← Optional "Try a sample" images
│   │   └── uploads/               ← Temporary uploads (deleted after prediction)
│   └── tests/                     ← live_test.py, test_flask.py, verify_routes.py
│
├── notebooks/
│   └── plant_disease_ensemble.ipynb   ← End-to-end workflow notebook
│
├── models/                        ← Saved models (auto-generated)
│   ├── knn_model.pkl
│   ├── svm_model.pkl
│   ├── rf_model.pkl
│   └── ensemble.pkl
│
├── reports/
│   ├── figures/                   ← Confusion matrices, per-class F1, model comparison PNGs
│   ├── classification_report_<model>_<full|field>.txt   (8 files)
│   ├── metrics_summary.csv
│   ├── robustness_test.csv
│   └── report_outline.md          ← Academic report outline
│
├── run_pipeline.py                ← Runs the training and evaluation pipeline
├── download_datasets.py           ← Dataset download helper
├── robustness_test.py             ← Robustness evaluation (writes reports/robustness_test.csv)
├── check_artifacts.py             ← Checks the expected artifacts exist
├── test_app.py
├── test_predictions.py
└── requirements.txt
```

---

## Dataset

Both datasets use a sub-folder-per-class layout, and the class names match across the two sources.
The models were trained on a **5-class subset** of the public datasets:

| Class | PlantVillage (lab) | PlantDoc (field) |
|-------|:---:|:---:|
| Corn_Gray_Leaf_Spot | 1,000 | 68 |
| Potato_Early_Blight | 1,000 | 117 |
| Tomato_Early_Blight | 1,000 | 88 |
| Tomato_Healthy | 1,000 | 63 |
| Tomato_Late_Blight | 1,000 | 111 |
| **Total** | **5,000** | **447** |

**Total: 5,447 images across 5 classes.**

> The **original** PlantVillage dataset has ~54,306 images (38 classes) and the **original**
> PlantDoc dataset has ~2,598 images (27 classes). All results in this project apply only to
> the subset and the 5 classes above.

`src/utils.py` walks the directory trees and builds a unified DataFrame with the columns
`file_path`, `label` and `source`. A **stratified 70 / 15 / 15** train / val / test split keeps every
class proportionally represented. The full test set contains **818** images and the field
(PlantDoc-only) subset of it contains **71**. Splits are saved as CSV files for reproducibility and
feature arrays are cached as compressed `.npz` files so extraction only runs once.

---

## Methodology

### 1. Preprocessing (`src/preprocessing.py`)

| Step | Method | Purpose |
|------|--------|---------|
| Resize | `cv2.resize` to 224×224 | Fixed input shape |
| Colour constancy | Gray-World + per-channel percentile stretch | Remove colour casts from different lighting |
| Illumination normalisation | CLAHE on the L\* channel of Lab\* (clip = 2.5) | Enhance local contrast, suppress uneven lighting |
| Leaf segmentation | 3-strategy cascade: ExG + HSV saturation → HSV green range → centre-bias Gaussian, with morphological clean-up | Isolate the leaf from the background; falls back to the full image if all strategies fail |

### 2. Training augmentation (`src/augmentation.py`)

Each training image gets 5 augmented copies built from random combinations of rotation, crop/zoom,
perspective warp, flips, brightness/contrast changes, shadow strips, hue/saturation shifts,
JPEG compression, motion blur and Gaussian noise. Augmentation is applied to the **training split
only**. PlantDoc (field) training samples receive **3× the sample weight** of PlantVillage samples
for SVM and RF, to counter the imbalance between lab and field images.

### 3. Feature engineering (`src/feature_extraction.py`)

| Family | Count | Description |
|--------|:---:|-------------|
| **Colour** | 20 | Mean and std of R, G, B, H, S, V channels; G/R ratio, G/B ratio, NDI = (G−R)/(G+R), ExG = 2G−R−B |
| **Texture** | 30 | GLCM contrast, correlation, energy, homogeneity (averaged over 4 directions) + 26-bin LBP histogram on foreground pixels |
| **Shape** | 16 | Normalised area and perimeter, compactness, eccentricity, aspect ratio, solidity, 7 log-scaled Hu moments, lesion count / density / area ratio |
| **Total** | **66** | Combined 1-D feature vector |

### 4. Models (`src/models.py`)

Every classifier is a `StandardScaler → Classifier` scikit-learn Pipeline, so scaling happens
automatically at training and inference time. All use **5-fold stratified GridSearchCV scored by
macro F1**, and the best estimator is refit on the training set.

| Model | Key settings | Hyperparameter search |
|-------|--------------|-----------------------|
| **KNN** | `weights='distance'` | `n_neighbors`, `metric` |
| **SVM** | RBF kernel, balanced class weights, probabilities via `CalibratedClassifierCV` | `C`, `gamma` |
| **Random Forest** | Balanced class weights | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` |

### 5. Weighted ensemble (`src/ensemble.py`)

`WeightedEnsembleClassifier` averages the three models' class-probability distributions:

```
P_ensemble(class | x) = Σ_i  w_i · P_i(class | x)  /  Σ_i w_i
```

Each weight `w_i` is the model's **validation accuracy**. The prediction is the class with the highest
ensemble probability. Probability columns are aligned across models so a model with a different class
subset is handled safely. The class implements `predict`, `predict_proba`, `score`, `save` and `load`.

### 6. Evaluation (`src/evaluation.py`)

Every model (and the ensemble) is evaluated on:

- **Full test set**: all test images from both datasets (818 images)
- **Field subset**: only PlantDoc test images (71 images), which targets the lab-to-field gap

Metrics: accuracy, macro precision, macro recall, macro F1 and per-class F1. Plots and text reports
are written to `reports/`.

---

## Results

All numbers come from `reports/metrics_summary.csv`.

### Full test set (818 images: lab + field)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|:---:|:---:|:---:|:---:|
| KNN | 0.8692 | 0.8693 | 0.8708 | 0.8683 |
| SVM | 0.8912 | 0.8920 | 0.8927 | 0.8894 |
| Random Forest | 0.8839 | 0.8852 | 0.8852 | 0.8832 |
| **Ensemble** | **0.8985** | **0.8988** | **0.8999** | **0.8981** |

### Field subset (71 PlantDoc images)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|-------|:---:|:---:|:---:|:---:|
| KNN | 0.2817 | 0.2973 | 0.3681 | 0.3052 |
| SVM | **0.4930** | **0.4935** | **0.6554** | **0.5089** |
| Random Forest | 0.3662 | 0.3681 | 0.4702 | 0.3764 |
| Ensemble | 0.4507 | 0.4532 | 0.5748 | 0.4701 |

### Ensemble per-class F1

| Class | Full test set (F1) | Field subset (F1) | Field support |
|-------|:---:|:---:|:---:|
| Corn_Gray_Leaf_Spot | 0.97 | 0.53 | 5 |
| Potato_Early_Blight | 0.90 | 0.40 | 25 |
| Tomato_Early_Blight | 0.87 | 0.40 | 11 |
| Tomato_Healthy | 0.94 | 0.56 | 6 |
| Tomato_Late_Blight | 0.82 | 0.46 | 24 |

Tomato Late Blight has the lowest recall on the full test set (0.76) and only 0.38 on field images,
where it is often confused with other classes.

### Robustness test (`robustness_test.py`, field subset)

`reports/robustness_test.csv` repeats the field-subset evaluation to measure how stable each model is:

| Model | Accuracy mean ± std | Accuracy range | F1 mean |
|-------|:---:|:---:|:---:|
| KNN | 28.2 % ± 2.8 | 21.1 – 35.1 % | 0.306 |
| SVM | 49.5 % ± 2.7 | 42.1 – 57.9 % | 0.512 |
| Random Forest | 36.7 % ± 2.8 | 28.1 – 43.9 % | 0.378 |
| Ensemble | 45.3 % ± 2.9 | 36.8 – 52.6 % | 0.473 |

### Discussion

- **Ensemble vs single models.** The ensemble beats every individual model on the full test set (89.9 %),
  but on the field subset SVM is better (49.3 % vs 45.1 %).
- **The gap is large.** Even the best model loses about 40 accuracy points between the full test set and field images.
  Mixed-dataset training, augmentation and field upweighting help, but do not close it.
- **Small field sample.** The field test set has only 71 images (5 to 25 per class), so field numbers are noisy
  (the robustness test shows ±3 points of spread). Treat field results as indicative, not exact.
- **Confident does not mean correct.** Predicted probabilities are not calibrated against field photos, so a high
  confidence can still be wrong.

### Figures

All plots are in `reports/figures/`, for example:

![Model comparison — accuracy](reports/figures/model_comparison_accuracy.png)

![Ensemble confusion matrix — full test set](reports/figures/confusion_matrix_ensemble_full.png)

![Ensemble confusion matrix — field subset](reports/figures/confusion_matrix_ensemble_field.png)

---

## Installation

```bash
# 1. Go to the project folder
cd plant-disease-classification

# 2. Create a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> Python 3.10 or higher is recommended (the project has also been run on Python 3.11).
> The pinned versions in `requirements.txt` are the ones the models were originally trained with.
> The web app has also been run with newer package versions (for example scikit-learn 1.9.1 and
> NumPy 2.x) and loaded the saved models without errors; if you see a version warning when loading
> the models, install the pinned versions or re-run `python run_pipeline.py`.

---

## How to Run

### Option A — Training pipeline

```bash
python run_pipeline.py
```

Trains KNN, SVM and RF, builds the ensemble, evaluates everything and writes `models/` and `reports/`.

### Option B — Jupyter Notebook

```bash
jupyter notebook notebooks/plant_disease_ensemble.ipynb
```

Run the cells top to bottom. Each step either executes or loads from cache if it was already done.
Start Jupyter from the **project root**, not from inside `notebooks/`.

### Option C — Web app

See [LeafLens Web Application](#leaflens-web-application).

### Other scripts

```bash
python download_datasets.py     # download / prepare the datasets
python robustness_test.py       # regenerate reports/robustness_test.csv
python check_artifacts.py       # check that models and reports exist
```

### Data layout requirement

```
data/plantvillage/<ClassName>/image.jpg
data/plantdoc/<ClassName>/image.jpg
```

Class names must match across datasets (for example both use `Tomato_Early_Blight`). The label is taken
directly from the sub-folder name.

---

## LeafLens Web Application

**LeafLens** is a Flask web app for trying the trained models in a browser. It uses the **existing** trained
models and the same inference code as the notebook (`src/predict.py`); it never retrains anything.

### Prerequisites

The models must exist in `models/`. If they do not, train them first with `python run_pipeline.py`.
Then install the web app packages. If a package is missing, install it individually so the scikit-learn
version your models were trained with is not changed:

```bash
pip install flask opencv-python-headless scikit-image scikit-learn pandas numpy joblib pillow tqdm
```

### Launch

```bash
cd leaflens_webapp
python app.py
```

Open **http://127.0.0.1:5000**. Press `Ctrl+Shift+R` after changing the design so the browser loads the
latest CSS. Other devices on the same Wi-Fi can use the network address printed in the terminal.
Stop the server with `Ctrl+C`.

### Pages

| Page | URL | Description |
|------|-----|-------------|
| Detect | `/` | Upload a leaf photo (or pick a sample) and get a diagnosis |
| Results | `/results` | Metrics, confusion matrices and reports read from `reports/` |
| About | `/about` | Project overview and methodology |

### Detection workflow

1. Upload a JPG / PNG leaf photo (max 16 MB) by clicking or dragging it onto the upload area, or click a
   **Try a sample** thumbnail.
2. Click **Detect Disease**. The image is sent to `POST /predict`.
3. The server runs the preprocessing and feature extraction, and all models predict.
4. The result card shows:
   - the predicted disease and the ensemble **confidence**,
   - a **"How each model voted"** table with the KNN, Random Forest and SVM predictions and confidences,
     followed by the final ensemble result and how many models agree,
   - the **severity** badge, a short description and the recommended action,
   - an expandable list of all class probabilities.
5. An AI disclaimer is shown under the Detect button and in the result card.

### Supported classes

Tomato Early Blight, Tomato Late Blight, Tomato Healthy, Corn Gray Leaf Spot, Potato Early Blight.

### Sample images

To enable the **Try a sample** buttons, put a few leaf photos in `leaflens_webapp/static/samples/`.
The helper script copies one image per class folder from your dataset:

```bash
cd leaflens_webapp
python make_samples.py                      # searches ../data by default
python make_samples.py "path/to/images"     # or search another folder
```

The buttons only appear when the folder contains images (JPG / PNG, up to 8 shown).

### API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Main page |
| `POST` | `/predict` | `multipart/form-data` with a `file` field. Returns JSON: `disease`, `display`, `confidence`, `severity`, `description`, `action`, `emoji`, `all_probs`, `model_votes`, `agreement` |
| `GET` | `/samples` | Lists the images in `static/samples/` |
| `GET` | `/results` | Evaluation results page |
| `GET` | `/about` | About page |
| `GET` | `/health` | Health check (`200` if models are loaded, `503` otherwise) |

Uploads are validated (type and size), saved temporarily, deleted after the prediction, and limited to
10 predictions per minute per IP address.

### Customising the interface

All look-and-feel lives in `leaflens_webapp/static/css/style.css` (colours are variables at the top of the
file) and the HTML files in `templates/`. When editing the templates, keep the element `id`s used by
`static/js/main.js` and the `/predict` route unchanged so detection keeps working.

---

## Module Reference

| Module | Key functions / classes |
|--------|------------------------|
| `src.preprocessing` | `preprocess_image`, `load_image`, `segment_leaf`, `normalize_illumination`, `color_constancy` |
| `src.augmentation` | Training-set image augmentation |
| `src.feature_extraction` | `extract_features`, `extract_features_from_dataset`, `get_feature_names` |
| `src.models` | `train_knn`, `train_svm`, `train_rf`, `train_all_models`, `save_model`, `load_model` |
| `src.ensemble` | `WeightedEnsembleClassifier`, `build_ensemble` |
| `src.evaluation` | `evaluate_all`, `evaluate_model`, `plot_confusion_matrix`, `plot_per_class_f1`, `plot_model_comparison` |
| `src.predict` | `load_all_models`, `predict_image` |
| `src.utils` | `build_full_dataframe`, `make_splits`, `load_splits`, `save_features`, `load_features`, `set_seed` |
| `leaflens_webapp.app` | Flask routes `/`, `/predict`, `/samples`, `/results`, `/about`, `/health` |

---

## Expected Outputs

After a full pipeline run you will find:

```
models/
  knn_model.pkl  svm_model.pkl  rf_model.pkl  ensemble.pkl

data/splits/
  train.csv  val.csv  test.csv
  train_features.npz  val_features.npz  test_features.npz

reports/
  metrics_summary.csv
  robustness_test.csv
  classification_report_{knn,svm,rf,ensemble}_{full,field}.txt   (8 files)

reports/figures/
  confusion_matrix_{knn,svm,rf,ensemble}_{full,field}.png        (8 files)
  per_class_f1_{knn,svm,rf,ensemble}_{full,field}.png            (8 files)
  model_comparison_accuracy.png
  model_comparison_f1.png
```

---

## Limitations

- **Predictions are AI-generated and can be wrong.** They do not replace the advice of an agricultural expert.
- **Lab-to-field gap.** Accuracy drops from about 90 % on the full test set to 28–49 % on field-only images
  (see [Results](#results)). Close-up photos with blurry backgrounds or unusual lighting are likely to be misclassified.
- **Small field test set.** Only 71 field images are in the test split, so field results are noisy.
- **Only 5 classes.** Any other plant or disease will still receive one of the 5 labels, but the result will be unreliable.
- **Single-leaf photos.** The system is designed for close-ups of one leaf, not whole plants or fruit.
- **Classical features.** Hand-crafted colour, texture and shape features cannot capture the fine patterns that
  deep CNN features can; Gray-World colour constancy can fail on images dominated by one colour.
- **Fixed advice.** Severity and treatment text come from a lookup table in `leaflens_webapp/app.py` (`DISEASE_INFO`).
- The app does not retrain models. After changing the data, re-run `python run_pipeline.py` and restart the app.

### Future work

- Add more real field images per class (especially Tomato Late Blight) and re-train.
- Calibrate probabilities on field images and show a warning when the models disagree or confidence is low.
- Compare against a fine-tuned pretrained CNN, using this ensemble as the classical baseline.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: src` | Run scripts and Jupyter from the project root |
| `ModuleNotFoundError: No module named 'flask'` (or `cv2`, `tqdm`, ...) | `pip install <module>` for the missing package (OpenCV is `opencv-python-headless`) |
| `FileNotFoundError: Dataset directory not found` | Add images to `data/plantvillage/` and `data/plantdoc/` with one sub-folder per class |
| `[WARNING] Could not read image` | The file is corrupted or unsupported; it is skipped automatically |
| SVM training very slow | Reduce the `C` / `gamma` grid in `models.py`, or use fewer CV folds |
| Web app prints `Failed to load models` or a scikit-learn version warning | Install the versions in `requirements.txt`, or retrain with `python run_pipeline.py` |
| Web app looks unchanged after editing CSS | Hard-refresh the browser with `Ctrl+Shift+R` |
| "Try a sample" buttons do not appear | Put JPG / PNG images in `leaflens_webapp/static/samples/` (or run `python make_samples.py`) |
| "How each model voted" table is missing | Make sure `leaflens_webapp/app.py` is the latest version; it returns `model_votes` from `/predict` |

---

## Dependencies

| Package | Pinned version | Purpose |
|---------|:---:|---------|
| opencv-python | 4.9.0.80 | Image I/O, colour conversion, morphology |
| scikit-image | 0.22.0 | GLCM, LBP |
| scikit-learn | 1.4.2 | KNN, SVM, RF, GridSearchCV, metrics |
| numpy | 1.26.4 | Array operations |
| pandas | 2.2.2 | DataFrame management |
| matplotlib | 3.8.4 | Plotting |
| seaborn | 0.13.2 | Confusion matrix heatmaps |
| joblib | 1.4.2 | Model serialisation |
| tqdm | 4.66.4 | Progress bars |
| Pillow | 10.3.0 | Image handling |
| notebook / ipykernel | 7.2.0 / 6.29.4 | Jupyter notebook |
| Flask | 3.x | LeafLens web app (`leaflens_webapp/requirements.txt`) |
