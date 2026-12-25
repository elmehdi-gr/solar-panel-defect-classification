# Demo app

Upload a photo of a solar panel: the app shows the three most likely classes with their confidence
and a Grad-CAM map of the zones the model looked at. It warns when the confidence is below 60 %, and it
checks whether the photo is already in the dataset.

## Model

ConvNeXt-Base, full fine-tuning, fold 0, trained on the 873-photo dataset with augmented copies.
This checkpoint reaches 0.920 accuracy on the 125 test photographs (mean macro-F1 of the 5 folds:
0.919 ± 0.008).

The weights are not in the repository (334 MB). The app expects them here:

```
checkpoints/convnext_base_full_f1_s0_k0.pt
```

To create this file, prepare the data (see the main README), then run:

```powershell
.\scripts\run_experiments.ps1 -Folds 0 -Models convnext_base -Strategies full
```

The runner skips a run that already has results: first delete
`results/runs/convnext_base_full_f1_s0_k0`.

## Run

From the repository root, with the virtual environment active:

```powershell
pip install -r requirements.txt
python app/app.py
```

Then open the address shown in the terminal (usually http://127.0.0.1:7860). To use another
checkpoint: `$env:PV_CHECKPOINT="checkpoints/<run_id>.pt"` before starting the app.

## Duplicate check

Every uploaded photo is compared with the 873 dataset photos, using a perceptual hash that survives
resizing, re-saving, 90° rotations and mirroring. The app then says one of these:

- **not found** in the dataset;
- **training photo:** the model learned from it, so the prediction is not a fair test;
- **validation photo:** not trained on, but used for early stopping;
- **test photo:** never seen during training, a fair test;
- **similar photo:** possibly an edited version of a dataset photo.

The check needs the dataset photos in `data/raw/` (see the main README), or the index made from them
(`data/cache/app_hash_index.npz`, which holds only their fingerprints). Without them the app still
predicts, and says that the check is off. The first start indexes the photos, which takes about a
minute. A heavily cropped or edited copy can be missed.

## Limits

- The model only knows the six classes: any other image is still assigned to one of them.
- Strong blur is its main weakness; rotation, moderate brightness changes and mild noise have little
  effect (`results/robustness.csv`).
