# Non-Destructive Fresh Produce Classification and Reference Nutrition Lookup Using MobileNetV3-Small

> **IS794 Deep Learning course project** — primary model: MobileNetV3-Small; comparison baseline: VGG-16.

## 📋 Overview

This project develops a lightweight image-classification prototype for identifying **30 fruit and vegetable categories** from RGB photographs. The primary dataset is described in the research notebooks as a **self-collected dataset** prepared by the project team. The main classifier is ImageNet-pretrained MobileNetV3-Small. VGG-16 is used as a direct research baseline under the same data partitions and evaluation protocol.

After classification, the Streamlit prototype can retrieve generic nutrition values from an optional, separately maintained CSV reference table. **The image model does not measure nutrient composition, freshness, ripeness, spoilage, food safety, or shelf life.** Nutritional values are reference data per 100 g, not measurements of the photographed item.

### Key Features

- **30-class RGB classification:** identify the produce category from an uploaded or camera-captured image.
- **MobileNetV3-Small main model:** ImageNet transfer learning with a 30-class classifier head.
- **VGG-16 baseline:** controlled comparison model; it is not the deployment model.
- **Leakage-aware evaluation:** SHA-256 exact-duplicate checks, dHash near-duplicate screening, 3-fold stratified cross-validation on development data, and a separate held-out test set.
- **Consistent preprocessing:** 224 × 224 input, letterbox resizing to preserve the portrait image geometry, and ImageNet normalization.
- **Top-5 predictions:** the Streamlit interface displays the five highest softmax scores.
- **Optional nutrition lookup:** retrieves reference nutrition information from `nutrition_reference.csv` when verified data are supplied.
- **Interpretability support:** the deployment notebook includes an optional Grad-CAM workflow for visual inspection.

### Key Contributions

1. A primary RGB image dataset and documented preprocessing/EDA workflow for 30 produce categories.
2. A leakage-aware comparison of MobileNetV3-Small and VGG-16 using common folds and a separate test set.
3. A deployable Streamlit prototype connecting image classification with reference nutrition lookup.
4. Explicit reporting of dataset limitations and the distinction between visual identification and laboratory-based nutritional measurement.

This project does **not** propose a new CNN architecture. Its practical contribution is the evaluated application workflow and its documented use of a lightweight pretrained classifier.

## Project Architecture / Research Workflow

### Research workflow

```mermaid
flowchart TD
    A[Primary RGB dataset: 149 photos / 30 classes] --> B[Metadata and image validation]
    B --> C[SHA-256 and dHash duplicate audit]
    C --> D[Development data: 3-fold stratified CV]
    D --> E[Compare MobileNetV3-Small and VGG-16]
    E --> F[Select MobileNetV3-Small]
    F --> G[Final evaluation on separate 30-image test set]
    G --> H[Export checkpoint and experiment metadata]
```

### Application workflow

```mermaid
flowchart LR
    A[Upload / camera RGB image] --> B[RGB conversion and 224x224 preprocessing]
    B --> C[MobileNetV3-Small]
    C --> D[Top-5 class scores]
    D --> E[Predicted produce class]
    E --> F[Optional nutrition_reference.csv lookup]
    F --> G[Streamlit result page]
```

## 🚀 Installation

### Requirements

- Python 3.10 or newer (Python 3.11 is recommended for a reproducible local environment).
- PyTorch and torchvision versions that are compatible with each other. The research notebook records a runtime using PyTorch 2.14.1 and torchvision 0.29.1; select the matching CPU or CUDA build for your computer using the official PyTorch installation selector.
- The remaining packages are listed in `requirements.txt` (application) and `requirements-training.txt` (notebooks/training).

### Setup

```bash
git clone https://github.com/Azriel2122/Final-Assignment-deep-learning.git
cd Final-Assignment-deep-learning

# Create and activate a virtual environment (Windows PowerShell shown)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install a matching PyTorch + torchvision build first, then the project packages
pip install torch torchvision
pip install -r requirements.txt
```

For macOS/Linux, activate the environment with `source .venv/bin/activate`. For notebook/model training dependencies, install `pip install -r requirements-training.txt`.

> **PyTorch note:** PyTorch and torchvision must be a compatible pair. If pip chooses incompatible builds for your operating system or CUDA version, install the pair from the official PyTorch selector first, then install the remaining requirements.

## 📊 Dataset Preparation

### Dataset name and source

**Dataset:** Project Primary Fresh Produce RGB Dataset (30 classes).  
**Source:** The modelling notebook identifies this as a self-collected primary dataset prepared by the project team.  
**Samples:** 149 JPEG photographs across 30 produce categories. Most classes contain five images; `Kol (Ungu)` contains four.  
**Original image dimensions:** 702 × 1600 pixels.  
**Target label:** produce category; there are no freshness, ripeness, nutrient-measurement, or shelf-life labels.

**Dataset access link:** `https://drive.google.com/drive/folders/1GGL8VlAJd0LtIdvk5XUZWFk9OiKpja--?usp=sharing`

**Collection details to complete before public release:** add the actual collection period, capture devices/conditions, how the specimens were selected, and confirmation that the team has permission to redistribute the photographs. These details are not fully recorded in the current project files, so they must not be guessed.

The course guideline requires primary data. Do not replace this dataset with a public benchmark downloaded from another repository. ImageNet weights are used only for transfer learning; the project-specific produce images remain the primary task dataset.

### Dataset split and audit

| Partition | Images | Use |
|---|---:|---|
| Initial training | 89 | Model fitting |
| Initial validation | 30 | Development validation |
| Held-out test | 30 | Final evaluation only |
| Development after near-duplicate screening | 118 | 3-fold stratified cross-validation and final development fit |

The dHash audit identified a visually similar candidate pair in the development partitions; the validation-side member was conservatively excluded from development while the 30-image test partition was kept separate. A low dHash distance is only a review flag, not proof that two images show the same physical specimen. Exact byte-identical files are checked separately with SHA-256.

### Archive structure

The notebook expects `produce_deep_learning_dataset.zip` containing:

```text
produce_deep_learning_dataset.zip
├── metadata.csv
├── class_counts.csv
└── dataset/
    ├── train/<class_name>/*.jpeg
    ├── validation/<class_name>/*.jpeg
    └── test/<class_name>/*.jpeg
```

Place the archive in `data/` or upload it when the notebook prompts. The archive is excluded from normal Git commits by `.gitignore`; publish it separately using an approved dataset link or GitHub Release asset, and put that link above.

## 🏋️ Training

1. Open `notebooks/01_dataset_cleaning_eda_reflection.ipynb` and upload/locate the primary dataset archive.
2. Run `notebooks/02_mobilenetv3small_vs_vgg16_research.ipynb` in Jupyter or Google Colab. A GPU is recommended, especially for VGG-16.
3. The research notebook performs the duplicate audit, preprocessing, 3-fold CV, model comparison, final test evaluation, and exports:
   - `artifacts/mobilenetv3_small_produce.pth` — main deployment checkpoint.
   - `artifacts/vgg16_baseline_audit.pth` — comparison artifact for research audit only.
   - `research_outputs/` — metrics, prediction logs, configuration, and confusion matrices.
4. Run `notebooks/03_deployment_and_gradcam.ipynb` to inspect predictions and the optional Grad-CAM visualization.

The key experiment settings in the recorded research notebook are: seed 42, input size 224 × 224, batch size 32, maximum 50 epochs, early-stopping patience 4, 3 folds, and ImageNet-pretrained weights. The VGG-16 head/fine-tuning configuration is a documented implementation assumption, not an exact reproduction of every detail in the cited paper.

## 📊 Results

The following values are transcribed from the recorded final summary output in the research notebook. Re-run the notebook to regenerate them if the code, dataset, or runtime changes.

| Model | CV accuracy (mean ± SD) | CV macro-F1 | Test accuracy (95% Wilson CI) | Test macro-F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small (main) | 93.2% ± 3.0% | 92.6% | 100% (30/30; 88.6–100%) | 100% | 100% |
| VGG-16 (baseline) | 89.0% ± 3.7% | 88.3% | 90% (27/30; 74.4–96.5%) | 87.8% | 90% |

Additional paired comparison: MobileNetV3-Small minus VGG-16 test accuracy = 10 percentage points; paired bootstrap 95% interval = 0 to 23.3 percentage points; exact McNemar p-value = 0.25.

**Interpretation:** MobileNetV3-Small achieved higher recorded CV and test metrics in this run. However, the paired difference was not statistically significant at the 0.05 level, and the test set contains only 30 photographs (approximately one image per class). The 100% test accuracy must not be interpreted as proof of perfect real-world generalization. The reported 82.2% VGG-16 result from Fahad et al. (2022) is context only because its 33-class freshness task and approximately 60,000-image dataset differ substantially from this 30-class identity task.

## 🏗️ Project Structure

```text
.
├── app.py                              # Streamlit application entry point
├── src/
│   └── inference.py                    # Checkpoint loading, preprocessing, top-k prediction
├── notebooks/
│   ├── 01_dataset_cleaning_eda_reflection.ipynb
│   ├── 02_mobilenetv3small_vs_vgg16_research.ipynb
│   ├── 03_deployment_and_gradcam.ipynb
│   └── README.md
├── tests/
│   └── test_inference.py               # Inference helper tests
├── data/README.md                      # Dataset placement and access notes
├── artifacts/README.md                 # Checkpoint placement notes
├── results/README.md                  # Generated result information
├── nutrition_reference_template.csv    # Blank, source-traceable nutrition template
├── requirements.txt                    # App dependencies
├── requirements-training.txt           # Notebook/training dependencies
├── requirements-dev.txt                # Optional development/test tools
├── pyproject.toml                       # Pytest/Ruff configuration
└── .gitignore
```

## 📝 Citation and References

This repository is a course project and is not currently a published paper. The following studies informed the project context and comparison methodology:

- Fahad, L. G., Tahir, S. F., Rasheed, U., Saqib, H., Hassan, M., & Alquhayz, H. (2022). *Fruits and Vegetables Freshness Categorization Using Deep Learning*. Computers, Materials & Continua, 71(3), 5083–5098. https://doi.org/10.32604/cmc.2022.023357. The published 82.2% result is not directly comparable to this project's task.
- Akter, T., et al. (2024). *A comprehensive review of external quality measurements of fruits and vegetables using nondestructive sensing technologies*. Journal of Agriculture and Food Research. https://doi.org/10.1016/j.jafr.2024.101068.

## 🙏 Acknowledgments

The project acknowledges the **Big Data Lab, Information Systems Study Program, Universitas Multimedia Nusantara (UMN)**, as required by the course project guideline. The project also acknowledges the team members who collected and prepared the primary image dataset which are Azriel Timons Fronimos, Revan Adrian, Darren Ameris Bayanaka

## 📧 Contact

For questions, bug reports, or suggestions, please contact witherkehaan@gmail.com

## 📜 License

No open-source license has been assigned to this repository yet.
