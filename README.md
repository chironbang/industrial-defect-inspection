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

## Deployment plan

### YOLO11n-seg on the FAU workstation

1. Verify GPU access and TensorRT availability directly in WSL2.
2. Export `best.pt` to FP32 ONNX and compare boxes, scores and masks with PyTorch on the same images.
3. Build a workstation FP32 TensorRT engine with `trtexec`.
4. Run one image end to end in Python with TensorRT and OpenCV. Save the annotated image locally.
5. Check predictions against PyTorch and benchmark accuracy, latency, throughput and memory on the 200 real test images.

### VLMs on the same workstation

Start with zero-shot evaluation, then explore supervised fine-tuning and GRPO. Deploy the selected VLM locally and compare it with YOLO on the same test images using metrics both models support.

Decide whether to pursue Jetson deployment after the workstation comparison.

## Dataset credit

MVTec AD © 2019 MVTec Software GmbH. The dataset is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the original dataset's `readme.txt` and `license.txt` for attribution and terms.
