# Gear tooth defect detection

This project detects missing and chipped teeth in camera photos of a gear. The defects are small, with half of the labelled boxes 31 px or less on a side in a 640 × 640 image.

Before training anything, I audited the public dataset and found that its published split leaks: 78% of the test files are copies of photos in the training set. I rebuilt the split so that each test fold holds whole recording bursts the model has never seen, and used it to compare two trained detectors (YOLO26s and RF-DETR Small) with two zero-shot models (OWLv2 and Qwen3-VL-8B). The better detector was then tested under 12 perturbations of lighting, camera position and image quality, and quantized to INT8 for CPU use.

## Main results

- YOLO26s scores AP50 1.000 on the published test split. The same model scores 0.763 ± 0.422 on held-out bursts and finds 1,236 of the 1,979 defects (62.5%).
- RF-DETR Small, trained and scored the same way, reaches 0.953 ± 0.086 AP50 and finds 1,854 defects (93.7%). Neither detector puts a box on any of the 999 defect-free photos.
- Most of the gap between the two comes from fold 0, which has only 158 chipped-tooth photos to train on. YOLO26s falls to 0.130 AP50 on that fold, while RF-DETR Small keeps 0.825.
- Lighting changes cost RF-DETR Small at most 3.1 points of recall, although small specular highlights put a box on up to 9.7% of the good gears. Recall falls to 0.011 when the gear is shrunk to 0.4 times its size, and to between 0.32 and 0.36 under the strongest defocus and motion blur.
- Neither zero-shot model is usable for this task. The best OWLv2 setting finds 10.7% of the defects and flags 15.2% of the good gears, and Qwen3-VL-8B answers "no" for every photo.
- Static INT8 makes the ONNX model 3.7 times smaller (115.1 MB to 30.9 MB) and 17% faster on one CPU thread, but defect recall drops from 0.937 to 0.851.

![AP50 and recall of YOLO26s and RF-DETR Small on each held-out fold](results/figures/cv_comparison.png)

Both detectors were trained at 640 px with library defaults and scored by one script (`scripts/evaluate.py`). It reports COCO AP, then picks a single confidence threshold on the validation fold and applies it once to the test fold. A defect counts as found when the photo gets a box of the right class at IoU 0.5 or more, and a false alarm is any box on a defect-free photo.

| Split | Model | AP50 | AP50-95 | Defects found | Recall, missing | Recall, chipped | False alarms |
|---|---|---|---|---|---|---|---|
| Published (leaky) | YOLO26s | 1.000 | 0.696 | n/a | n/a | n/a | n/a |
| 4 folds by burst | YOLO26s | 0.763 ± 0.422 | 0.393 ± 0.251 | 1,236 of 1,979 | 0.862 | 0.392 | 0 of 999 |
| 4 folds by burst | RF-DETR Small | 0.953 ± 0.086 | 0.486 ± 0.155 | 1,854 of 1,979 | 0.962 | 0.912 | 0 of 999 |

AP values are the mean ± standard deviation over the four folds, and the other columns are pooled over all 2,978 photos. The published-split row comes from the Ultralytics validator, which reports a recall of 1.000 on that split.

## Dataset and split

The data is the [Gear dataset](https://universe.roboflow.com/defect-detection-wprpq/gear-comd6) by DEFECT DETECTION on Roboflow Universe, under CC BY 4.0. `scripts/audit.py` writes the full audit to [results/data_audit.md](results/data_audit.md).

The 8,269 exported files come from only 3,417 source photos. Most photos (2,424) were uploaded three times as rotated or sheared copies, and the copies were then split at random, so 645 of the 827 test files (78.0%) and 1,334 of the 1,653 validation files (80.7%) have a copy of the same photo in the training set. A score on this split mostly measures how well the model remembers its training photos.

Camera_601 took 2,978 of the source photos over 12 minutes on one day, in 13 bursts (a new burst starts after a pause of more than 5 s). Frames within a burst are nearly identical, so even a split without duplicate files would leak if it cut through a burst. The other 439 photos are stock images, screenshots and webcam shots with boxes around whole gears, and I left them out. The exported class names turned out to be lines of a Roboflow README file. I looked at crops of each class, mapped class 3 to `missing_tooth` and class 5 to `chipped_tooth`, and dropped the other four classes, which hold 20 boxes in total (`configs/classes.yaml`).

The clean dataset keeps one file per Camera_601 photo: 1,979 photos with a defect and 999 without. I split it into four folds of whole bursts (`configs/splits/folds.yaml`). Run *f* tests on fold *f*, uses the next fold for validation (choosing the checkpoint and the threshold) and trains on the other two, so every photo is tested once by a model that has not seen its burst.

## Limitations

All photos come from one camera in a single 12-minute session, and each condition appears to be a single gear. The results therefore show how well a model handles new bursts of the same gear, not other gears or cameras. The cross-validation runs use one seed, so the spread between folds is the only measure of variation.

## Repository layout

```
configs/            class mapping, burst list, fold assignment and per-photo manifest
scripts/            audit, dataset building, training, evaluation, robustness, zero-shot and deployment
results/
  data_audit.md     dataset audit written by scripts/audit.py
  figures/          audit, cross-validation and robustness figures
  metrics/          one JSON file per run; every number above comes from these files
```

The dataset, trained weights and ONNX models are not in the repository.

## Reproducing the results

The code was run with Python 3.11 on an NVIDIA RTX 5090.

```bash
conda create -n gearvis python=3.11 && conda activate gearvis
pip install -r requirements.txt
```

Export the Roboflow Gear dataset in YOLO format with auto-orient only (no augmentation) to `../data/gear-fork-v1/yolo`, then run the steps below. Commands that take a fold run once for each fold `F` from 0 to 3.

```bash
# 1. Audit the export and build the datasets
python scripts/audit.py --data ../data/gear-fork-v1/yolo --out results
python scripts/make_published.py --src ../data/gear-fork-v1/yolo --dst ../data/gear-published
python scripts/make_clean.py --src ../data/gear-fork-v1/yolo --dst ../data/gear-clean
python scripts/make_folds.py --src ../data/gear-clean --dst ../data/gear-cv

# 2. YOLO26s on each fold
python scripts/train_yolo.py --data ../data/gear-cv/foldF/data.yaml --name yolo26s_cv_fF_s0
python scripts/predict_yolo.py --weights ../runs/yolo26s_cv_fF_s0/weights/best.pt --data ../data/gear-cv/foldF --split val --out ../runs/yolo26s_cv_fF_s0/dets_val.json
python scripts/predict_yolo.py --weights ../runs/yolo26s_cv_fF_s0/weights/best.pt --data ../data/gear-cv/foldF --split test --out ../runs/yolo26s_cv_fF_s0/dets_test.json
python scripts/evaluate.py --data ../data/gear-cv/foldF --run ../runs/yolo26s_cv_fF_s0 --name yolo26s_cv_fF_s0
python scripts/cv_summary.py --prefix yolo26s_cv

# 3. RF-DETR Small on each fold, the comparison figures and the robustness tests
python scripts/train_rfdetr.py --data ../data/gear-cv/foldF --name rfdetr_s_cv_fF_s0
python scripts/predict_rfdetr.py --weights ../runs/rfdetr_s_cv_fF_s0/checkpoint_best_ema.pth --data ../data/gear-cv/foldF --split val --out ../runs/rfdetr_s_cv_fF_s0/dets_val.json
python scripts/predict_rfdetr.py --weights ../runs/rfdetr_s_cv_fF_s0/checkpoint_best_ema.pth --data ../data/gear-cv/foldF --split test --out ../runs/rfdetr_s_cv_fF_s0/dets_test.json
python scripts/evaluate.py --data ../data/gear-cv/foldF --run ../runs/rfdetr_s_cv_fF_s0 --name rfdetr_s_cv_fF_s0
python scripts/cv_summary.py --prefix rfdetr_s_cv
python scripts/plot_cv.py --data ../data/gear-cv --runs ../runs
python scripts/robustness.py --data ../data/gear-cv --runs ../runs
python scripts/plot_robustness.py

# 4. Zero-shot models
python scripts/zero_shot_owl.py --data ../data/gear-clean --out ../runs/zero_shot/owlv2.json
python scripts/zero_shot_vlm.py --data ../data/gear-clean --out ../runs/zero_shot/vlm.json
python scripts/zero_shot_eval.py --data ../data/gear-cv --owl ../runs/zero_shot/owlv2.json --vlm ../runs/zero_shot/vlm.json

# 5. ONNX export, INT8 quantization and latency (see the docstring of deploy.py for each step)
python scripts/deploy.py build --fold F
```

## Licence

The code is licensed under AGPL-3.0 (see [LICENSE](LICENSE)), the same licence as Ultralytics YOLO, which it uses. RF-DETR, OWLv2 and Qwen3-VL-8B-Instruct are under Apache-2.0, and the Gear dataset is under CC BY 4.0.
