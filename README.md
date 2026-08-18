# INSTAHAM Training Pipeline - Local and Colab Edition

This package contains the ordered INSTAHAM training notebooks, including the dedicated post-baseline YOLO architecture-modification stage, reusable Python modules, metadata templates, objective traceability, and thesis-ready evaluation outputs.

It corrects the earlier package by adding:

- explicit SOP/objective-to-output traceability;
- view-model false weight-acceptance analysis;
- YOLO precision, recall, F1, mAP50, mAP50-95, mean union IoU, repeated-seed summaries, robustness groups, GFLOPs, file size, latency, and peak-memory profiling;
- nested grouped cross-validation and complete XGBoost error analysis;
- CNN repeated-seed summaries, confusion matrices, per-class reports, computational profiles, and controlled robustness evaluation;
- offline routing, failure coverage, Pareto-based component selection, and Chapter 4 output indexing.

The package still does **not** implement the mobile app, model export, quantization, user interface, or actual phone benchmarking.


## 0. Where this can run

The same notebooks can run in:

- Google Colab;
- Windows or Linux with JupyterLab;
- macOS with CPU or Apple Metal (`mps`) support.

A GPU is not required for dataset preparation or XGBoost. Final YOLO and CNN training will run on CPU, but it can be very slow. The default runtime setting is `device: auto`, which uses CUDA only when an NVIDIA-compatible PyTorch installation is available, uses Apple `mps` when available, and otherwise falls back to CPU.

To force CPU and completely avoid CUDA execution, edit `configs/project.yaml`:

```yaml
runtime:
  device: cpu
  num_workers: 0
  amp: false
```

CUDA code remains in the package only as optional acceleration for Colab or an NVIDIA GPU. It is guarded and is not required for CPU execution.


## 1. Run order

1. `01_dataset_audit_and_grouped_splits.ipynb`
2. `02_view_and_quality_dataset_preparation.ipynb`
3. `03_view_suitability_training.ipynb`
4. `04_segmentation_data_preparation.ipynb`
5. `05_yolo_training_and_comparison.ipynb` — baseline YOLO 5-fold CV only
6. `05B_yolo_ldconv_acmix_modification.ipynb` — LDConv/ACmix CV, baseline-vs-modified selection, final YOLO test
7. `06_weight_feature_extraction.ipynb`
8. `07_xgboost_training_and_evaluation.ipynb`
9. `08_health_cnn_training_and_comparison.ipynb`
10. `09_final_pipeline_evaluation.ipynb`

Read `OBJECTIVES_TRACEABILITY.md` before final runs.

## 2. Project and dataset structure

Place datasets under the extracted project folder:

```text
INSTAHAM_Training_Notebooks_LOCAL_COLAB/
├── data/raw/
│   ├── PIGRGB-Weight/
│   │   ├── RGB_3394/
│   │   ├── MASK_3394/
│   │   └── RGB_9579/
│   ├── PigLife/
│   │   ├── Image/train/
│   │   ├── Image/test/
│   │   ├── Names/
│   │   ├── pig_coco_train.json
│   │   └── pig_coco_test.json
│   ├── PigSkinDisease/
│   └── Porac Pig Dataset/
├── notebooks/
├── src/
├── configs/
├── metadata/
└── artifacts/
```

For local use, start JupyterLab from the project root. The notebooks will usually locate `configs/project.yaml` automatically. You may instead set `PROJECT_ROOT` in the first setup cell to an absolute path.

For Colab, the project may remain in Drive, but large datasets should be copied and extracted into the runtime's local storage for faster training. Persist checkpoints and artifacts back to Drive after every run.

## 3. Installation

### Local Windows/Linux/macOS

Create and activate a virtual environment, then install PyTorch for your hardware before the remaining requirements.

CPU-only Windows users may run:

```bat
setup_local_cpu.bat
```

CPU-only Linux/macOS users may run:

```bash
./setup_local_cpu.sh
```

For an NVIDIA GPU, install the matching PyTorch build using the official PyTorch installation selector, then run:

```bash
python -m pip install -r requirements-local.txt
jupyter lab
```

For Apple silicon, install normal macOS PyTorch, leave `runtime.device: auto`, and the notebooks will use `mps` when available.

### Google Colab

```bash
pip install -r requirements-colab.txt
```

Restart the runtime when requested. Each notebook writes `artifacts/environment.json` so package versions and available accelerators are recorded.

### Runtime settings

Edit `configs/project.yaml`:

```yaml
runtime:
  device: auto       # auto, cpu, cuda, cuda:0, or mps
  num_workers: 0     # safest for Windows notebooks; try 2-4 on Colab/Linux
  amp: auto          # mixed precision is used only on CUDA

yolo:
  cache: false
```

`cache` is not required. Ultralytics defaults to no image caching. Leave it `false` unless disk input is a verified bottleneck and enough RAM or disk space is available. This setting is unrelated to `torch.cuda.empty_cache()`, which only releases unused GPU memory during optional CUDA profiling.


## 4. Manual work before final training

### View labels

Run Notebook 2 and manually approve:

- `dorsal_valid`: top-down, one pig, whole body, acceptable posture;
- `health_only`: usable for skin-condition assessment but not weight;
- `reject`: no pig, multiple pigs, severe crop, blur, obstruction, or unusable view.

The view test must include enough independent examples of all three classes. Do not train only on PIGRGB positives.

### Porac metadata

Complete `metadata/porac_pig_metadata_template.csv` wherever known:

- `pig_id`, `farm_id`, `breed`;
- `view_label`, `whole_body_visible`, `single_pig`;
- `reference_complete`, `health_usable`.

### Reference endpoints

Notebook 6 creates `metadata/porac_reference_annotations.csv`. Mark the two endpoints of the reference object and approve only images where the full reference lies on the same ground plane as the pig.

Reference dimensions are read per image:

- meter stick: 100 cm;
- rectangular stick: 131 cm by 3 cm;
- no reference: no Porac physical weight prediction.

The code is parameterized and is not permanently restricted to a meter stick.

## 5. Dataset rules

### PIGRGB-Weight

RGB and mask paths are paired by matching relative paths. Folder-level capture groups are the minimum grouping unit. Replace them with true pig IDs when a mapping becomes available.

### PigLife

Repeated JSON image records are deduplicated while all pig instances are retained. Frames are grouped by source sequence, not by the supplied frame-level split. Infrared images are excluded from the RGB study. Filename metadata are decoded into view, growth stage, lighting/vision, environment, and challenge indicators where available.

### Pig Skin Disease

`Unlabeled` is excluded. Roboflow augmented variants are grouped by original source stem so variants do not cross train, validation, and test sets. The final retained count may differ from the README raw-export count and must be reported from Notebook 1.

### PoracPig

Porac remains independent from public-data training unless the methodology explicitly changes. Images without a reference may support view routing, segmentation, and health-only behavior, but not physical weight estimation.

## 6. Final experiment protocol

### View routing

- One MobileNetV4-Conv-Small routing model.
- Grouped fixed split.
- Report accuracy, macro-F1, per-class recall, confusion matrix, false weight acceptance, and threshold coverage.

### YOLO

Primary comparison:

- YOLO11n-seg
- YOLO11s-seg
- YOLO26n-seg
- YOLO26s-seg

Final thesis protocol: development-only **5-fold CV** with seeds `42, 43, 44` for all four unmodified baseline architectures. Notebook 5 selects the winning baseline architecture without touching the permanent test. Notebook 05B then applies the LDConv + ACmix neck modification **only to that winning architecture**, repeats the same folds/seeds and training protocol, compares baseline versus modified using CV only, locks the final variant, and then evaluates the permanent fixed test once.

The current baseline training recipe is preserved for a controlled architectural comparison: AdamW, initial learning rate 0.001, batch size 8, up to 200 epochs, and the same early-stopping policy for baseline and modified runs. The Chen et al. paper is used only as the architectural basis for the LDConv/ACmix neck modification; its separate training recipe and ShuffleNetV2 backbone are not copied.

### XGBoost

Reported results use nested grouped cross-validation to avoid reporting performance from the same folds used to tune parameters. Report ground-truth-mask and predicted-mask experiments separately.

Before weight features are extracted, Notebook 6 converts each whole-pig mask into a dorsal torso/back mask using deterministic PCA-based head/tail trimming plus a robust lateral torso envelope that suppresses leg protrusions. RA, LC, BL, BW, and E are computed from that torso mask, not directly from the whole-pig mask.

PIGRGB fixed-camera pixel features and Porac physical-centimeter features are separate feature spaces. Do not pool them without a valid common calibration.

### Health CNNs

Train MobileNetV4, ShuffleNetV2, and GhostNetV3 using source-grouped **5-fold CV** and seeds `42, 43, 44`, while keeping the permanent fixed test outside CV. Health-CNN training uses Adam with learning rate 0.0001 and ReduceLROnPlateau on validation loss (`factor=0.5`, `patience=20`). Checkpoint selection uses validation macro-F1.

CrossEntropyLoss receives model logits directly. Softmax is applied only when class probabilities are needed for evaluation or inference. Controlled darkness, brightness, blur, and JPEG tests are robustness proxies, not independent field datasets.

## 7. Saved outputs

```text
artifacts/
├── manifests/
├── splits/
├── metrics/
├── figures/
├── chapter4_tables/
├── view_model/
├── yolo_runs/
├── weight_features/
├── xgboost_runs/
├── health_runs/
└── final/
```

Notebook 9 creates:

- `selected_models.json`;
- `objective_output_check.csv`;
- `routing_coverage.csv`;
- `chapter4_output_index.csv`;
- final limitations and task-specific comparison tables.

## 8. Stop conditions

Do not begin final training when any of these are true:

- source groups overlap between splits;
- view labels are not manually approved;
- the health dataset contains source variants across splits;
- Porac endpoints or dimensions are missing for an image used in weight estimation;
- a final run still has smoke settings;
- only one seed was run while the paper claims repeated-seed results;
- a metric required by `OBJECTIVES_TRACEABILITY.md` is absent.

## 9. Claims that are not allowed before app testing

Do not claim:

- real-time performance on smartphones;
- mobile latency based on Colab latency;
- veterinary diagnosis;
- Porac cross-farm generalization without farm and pig identifiers;
- standalone Porac segmentation IoU/mAP without Porac ground-truth masks;
- a globally optimal YOLO-CNN combination.

The final defensible claim is that the notebooks identify **task-specific models with the best observed accuracy-efficiency trade-off for subsequent mobile integration**.
