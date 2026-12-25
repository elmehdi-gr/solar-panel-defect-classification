# Transfer Learning for Solar Panel Defect Classification

Deep-learning project, Master ISI S3 (2026-2027), supervised by Pr. Mustapha AATILA.

**Team:** El Mehdi G'RIGUAA, Ahmed TRISSI, Mohammed AICH, Moussa OMAR MERANEH

We classify photographs of solar panels into six conditions (**Bird-drop, Clean, Dusty,
Electrical-damage, Physical-Damage, Snow-Covered**) and study how well transfer learning works when
only a small, imbalanced dataset is available. Four ImageNet-pretrained networks (ResNeXt-101,
DenseNet-201, Swin-Base, ConvNeXt-Base) are adapted with three strategies (feature extraction,
partial fine-tuning, full fine-tuning) and compared with a CNN trained from scratch, under the same
training conditions and with 5-fold cross-validation.

**Live demo:** <https://huggingface.co/spaces/griguaa/solar-panel-defect-classification>

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source in `paper/`)

## Results

Mean ± standard deviation over the 5 cross-validation models, on the same 125 test photographs.
Best strategy of each network (both for ConvNeXt-Base, which are tied):

| Model | Strategy | Accuracy | Macro-F1 | AUC | Parameters (M) |
|---|---|---|---|---|---|
| Swin-Base | partial | 0.918 ± 0.014 | **0.921 ± 0.016** | 0.995 | 86.8 |
| ConvNeXt-Base | partial | 0.920 ± 0.014 | 0.920 ± 0.018 | 0.993 | 87.6 |
| ConvNeXt-Base | full | **0.922 ± 0.007** | 0.919 ± 0.008 | **0.996** | 87.6 |
| ResNeXt-101 | partial | 0.870 ± 0.017 | 0.867 ± 0.020 | 0.986 | 86.8 |
| DenseNet-201 | full | 0.862 ± 0.017 | 0.857 ± 0.019 | 0.987 | 18.1 |
| CNN from scratch | full | 0.757 ± 0.054 | 0.732 ± 0.054 | 0.937 | 1.2 |

All 13 configurations: [`results/table_global.csv`](results/table_global.csv).

![Confusion matrices](results/fig_confusion.png)

- **Data efficiency:** with 60 training photographs, the pretrained models reach a macro-F1 of
  0.73-0.75, about what the CNN from scratch reaches with all 598 (0.76).
- **Number of augmented copies:** ConvNeXt-Base stays between 0.92 and 0.93 whatever the number of
  copies; the CNN from scratch goes from 0.69 without copies to 0.76 with 800 images per class.
- **Robustness:** tested under blur, noise, brightness changes and rotation; strong blur is the main
  weakness ([`results/robustness.png`](results/robustness.png)).
- **Grad-CAM:** maps of [correct](results/gradcam_correct.png) and [wrong](results/gradcam_errors.png)
  predictions.

## Method

- **Data:** 873 photographs in 6 classes (84 to 186 per class). A stratified test set of 125 photos
  is held out; the other 748 form 5 folds. Near-duplicate photos, found with a perceptual hash,
  always stay in the same partition; a second check over flips and rotations finds the same groups.
- **Class balance:** after the split, class-aware augmented copies bring every class to 500 training
  images per fold (3,002 copies in total). Validation and test sets contain only real photographs.
- **Training:** AdamW, learning rate 1e-3 (new head) and 1e-4 (pretrained layers), cosine schedule,
  batch 32, 224 × 224 images, at most 50 epochs with early stopping (patience 10). The CNN from
  scratch gets 100 epochs and patience 20. Partial fine-tuning unfreezes the last 30 % of the
  parameter tensors.

## Repository layout

```
configs/      base.yaml (settings shared by every model) and one config per training run
src/          data loading, models, training loop, metrics, Grad-CAM
scripts/      split, augmentation, image cache, experiment runners, tables and figures
app/          demo app: upload a photo, get the prediction and its Grad-CAM map
data/         splits*.csv: test set and folds (the photos are not in the repository)
results/      tables, figures, metrics and predictions of every run, training logs
paper/        LaTeX source, figures and PDF
```

## Dataset

Kaggle, *Solar Panel Defect Classification*:
<https://www.kaggle.com/datasets/salonipandagale/solar-panel-defect-classification-dl-project/data>

Put the six class folders in `data/raw/`: `Bird-drop`, `Clean`, `Dusty`, `Electrical-damage`,
`Physical-Damage`, `Snow-Covered`. `data/splits.csv` gives the test / fold assignment of every
photograph, so the split is the one used in the paper.

## Reproducing the results

Tested on Windows with an NVIDIA RTX A1000 (8 GB), Python 3.13, PyTorch with CUDA and timm 1.0.31.
Run everything from the repository root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt                             # install the CUDA build of PyTorch first

python scripts/augment_dataset.py                           # augmented copies (training folds only)
python scripts/build_cache.py --splits data/splits_aug.csv  # resized images
.\scripts\run_experiments.ps1                               # 65 runs, about 10 h
python scripts/make_report_assests.py                       # results table, curves, confusion, ROC
python scripts/robustness.py
python scripts/make_gradcam_figures.py

.\scripts\run_efficiency.ps1                                # 10 / 25 / 50 / 100 % of the photos
python scripts/analyze_efficiency.py
.\scripts\run_target_sweep.ps1                              # 300 / 800 training images per class
python scripts/analyze_target_sweep.py
```

The runners skip the runs that already have results in `results/`: to retrain a run, delete its
folder first. The trained weights are not in the repository (334 MB per ConvNeXt-Base model).

## Demo app

`app/app.py` predicts the class of an uploaded photo, shows its Grad-CAM map and tells whether the
photo is already in the dataset (and was used for training). It needs the trained
ConvNeXt-Base checkpoint, which `run_experiments.ps1` creates: see [`app/README.md`](app/README.md).

## Contributions

| Member | Tasks |
|---|---|
| El Mehdi G'RIGUAA | Project coordination. Set-up and validation of the GPU environment. Class balancing of the training data. Lead on the main experiment (four pretrained models × three strategies, 5-fold cross-validation, and the CNN from scratch) and on the hyperparameter search. Result tables and figures, and comparative analysis. Duplicate check in the demo app and its online deployment. GitHub repository. Assembly and final review of the paper. |
| Ahmed TRISSI | Code base, with Mohammed and Moussa: project structure, data loader, model registry and training loop. Lead on the dataset analysis: near-duplicate detection, held-out test set and leakage-free, stratified 5-fold split. |
| Mohammed AICH | Code base, with Ahmed and Moussa. Lead on the data-efficiency study (training on 10, 25, 50 and 100% of the data) and on the robustness tests (blur, brightness, noise and rotation). |
| Moussa OMAR MERANEH | Code base, with Ahmed and Mohammed. Lead on interpretability (Grad-CAM heatmaps of correct and wrong predictions) and on the first version of the demo application. |
