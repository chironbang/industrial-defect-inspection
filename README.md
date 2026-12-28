# Industrial Defect Inspection and Edge AI

This project studies how well models can classify and localize industrial defects with limited labeled data. We trained YOLO11n-seg on four MVTec AD categories using original images alone and with copy-paste augmentation.

The longer-term goal is to compare lightweight CNNs and vision-language models (VLMs) on the same workstation and study how much supervised training helps GRPO.

## Setup

Run the commands from the repository root on Linux or WSL. The pipeline uses symbolic links to share images across annotation formats.

```bash
conda create -n defect-det python=3.13
conda activate defect-det
python -m pip install -r requirements.txt
```

Download [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and extract the following categories into `data/raw/mvtec/`. Each category must contain its original `train/`, `test/` and `ground_truth/` directories.

```text
data/raw/mvtec/
├── tile/
├── toothbrush/
├── wood/
└── zipper/
```

## Prepare the dataset

Run these scripts in order. They preserve the original images and masks and write generated files under `data/processed/mvtec/`.

```bash
python src/convert2coco.py
python src/convert2yolo.py
python src/split_dataset.py
python src/augment.py
```

| Script | Output |
|---|---|
| `convert2coco.py` | One COCO file with a box and run-length encoded mask per 8-connected defect region |
| `convert2yolo.py` | Normalized polygons for 18 defect classes and empty labels for normal images |
| `split_dataset.py` | Image lists for defect templates, augmentation backgrounds and normal examples, using seed 42 |
| `augment.py` | Copy-paste examples, matching labels, final split lists and `data.yaml` |

The COCO annotations are in `coco_format/annotations/instances.json`. The YOLO dataset is in `yolo_format/`. Its `data.yaml` records the absolute dataset path, so update that path if you move the dataset.

## Experimental splits

The original subset contains 1,166 images, including 293 defective images with 497 annotated regions. All defective images came from MVTec's original test set. This project creates a **custom supervised split**, so results are not directly comparable with the standard MVTec anomaly detection benchmark.

| Split | Real defective | Synthetic defective | Real normal | Synthetic normal | Total |
|---|---:|---:|---:|---:|---:|
| Train | 95 | 1,800 | 40 | 40 | 1,975 |
| Validation | 38 | 900 | 20 | 20 | 978 |
| Test | 160 | 0 | 40 | 0 | 200 |

Each defect class contributes 100 synthetic training images and 50 synthetic validation images. The pipeline reuses some backgrounds as normal examples within each split. Training, validation and test use separate source images. The test set contains only real images.

## Inspect the annotations

Open [the exploration notebook](notebooks/01_data_exploration.ipynb) in VS Code, select the `defect-det` Python environment and run the cells in order. The final cells compare raw masks with COCO instances and overlay YOLO polygons and boxes on augmented images.

- **Combined defects.** Regions in `wood_combined` and `zipper_combined` inherit the image label. Their individual defect types are unknown.
- **Mask fidelity.** YOLO polygons reproduced 485 of 497 masks exactly in the OpenCV check. Outer contours filled small holes in 12 masks. The COCO masks retain the original pixels.
- **Augmentation artifacts.** Rectangular patches can introduce visible seams or transfer background pixels, especially around toothbrush heads.

## YOLO11n-seg results

**TensorRT cut mean GPU inference time from about 16 ms to 7.6 ms per image.** Both models ran about 2.1× faster on the GPU and 1.6× faster end to end. Across the four accuracy metrics, the largest difference between backends was 0.14 percentage points.

### Accuracy on 200 real test images

The original model trained on 135 real images. The augmented model trained on the same images plus 1,840 copy-paste examples. Both used the same 978 validation images, including 920 synthetic examples.

| Training | Backend | Box mAP50 | Box mAP50–95 | Mask mAP50 | Mask mAP50–95 |
|---|---|---:|---:|---:|---:|
| Original | PyTorch | 70.43% | 44.37% | 68.77% | 42.80% |
| Original | TensorRT | 70.57% | 44.49% | 68.91% | 42.88% |
| Augmented | PyTorch | 68.83% | 45.42% | 68.43% | 42.65% |
| Augmented | TensorRT | 68.83% | 45.47% | 68.43% | 42.66% |

**Copy-paste augmentation had mixed results.** In PyTorch, box mAP50–95 rose by 1.05 percentage points while box mAP50 fell by 1.60 points. Both mask metrics changed by less than 0.35 points. These results cover one training run per condition on one split. They do not establish whether the small differences would persist across training seeds.

### Workstation performance

We tested FP32 inference on an NVIDIA RTX A6000 under WSL2 with a batch size of 1 and 640 × 640 inputs. We exported each checkpoint to ONNX and built the TensorRT engine with `trtexec --noTF32`. Both backends used the same preprocessing, class-aware NMS and mask reconstruction.

| Training | Backend | GPU latency (ms) | End-to-end latency (ms) | Images/s | GPU memory (MiB, approx.) |
|---|---|---:|---:|---:|---:|
| Original | PyTorch | 16.37 ± 0.99 | 26.41 ± 4.29 | 37.86 | 172 |
| Original | TensorRT | 7.70 ± 0.84 | 16.84 ± 3.48 | 59.40 | 82 |
| Augmented | PyTorch | 16.16 ± 0.80 | 26.50 ± 4.76 | 37.74 | 172 |
| Augmented | TensorRT | 7.61 ± 0.84 | 16.73 ± 3.62 | 59.76 | 82 |

- **Timing.** After 20 warm-up iterations, we measured mean ± standard deviation over 200 images at confidence 0.25. CUDA events timed model execution. End-to-end latency includes preprocessing, memory transfers and postprocessing, excluding disk I/O and visualization. Images/s is the reciprocal of mean end-to-end latency in seconds.
- **Memory.** We measured the drop in device-wide free memory from before model loading to after warm-up. This estimate can include other GPU activity and does not measure peak usage.
- **Accuracy.** A separate pass at confidence 0.001 saved predictions for each image. We used Ultralytics to match boxes and masks against the YOLO polygon labels at IoU thresholds from 0.50 to 0.95.

The [benchmark script](src/deployment/yolo/workstation/benchmark.py) saves `metrics.json` and per-image predictions. The [evaluator](src/deployment/yolo/evaluate_predictions.py) writes `accuracy.json` in the same `outputs/deployment/yolo/workstation/benchmark/<experiment>/<backend>/` directory.

## VLMs on the same workstation

Start with zero-shot evaluation, then explore supervised fine-tuning and GRPO. Deploy the selected VLM locally and compare it with YOLO on the same test images using metrics both models support.

Decide whether to pursue Jetson deployment after the workstation comparison.

## Dataset credit

MVTec AD © 2019 MVTec Software GmbH. The dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the original dataset's `readme.txt` and `license.txt` for attribution and terms.
