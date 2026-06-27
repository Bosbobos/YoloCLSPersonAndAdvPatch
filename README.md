# Person YOLO11 Classification and Patch Lab

Autonomous notebooks and helpers for:

- building a 224x224 `person` / `no_person` classification dataset from Open Images V7 metadata;
- fine-tuning a YOLO11 classification backbone with live training plots;
- training a 56x56 adversarial patch against the trained classifier.

Run notebooks from this directory or from the repository root with the `IAD` conda environment.

Class order is fixed:

```text
0 = no_person
1 = person
```

The code is intentionally independent of the rest of the repository.

## Run order

1. `01_download_openimages_person_cls.ipynb`
2. `02_train_yolo11_person_cls.ipynb`
3. Put the flat patch dataset into `data/COCO_people`
4. `03_train_adversarial_patch.ipynb`

`outputs/classifier/best.pt` is a local PyTorch checkpoint saved by these helpers. Load it with
`src.modeling.load_trained_cls_checkpoint(...)`, not with `ultralytics.YOLO(best.pt)`.
