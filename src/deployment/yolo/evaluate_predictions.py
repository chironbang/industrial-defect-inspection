import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics.data.utils import img2label_paths, polygons2masks
from ultralytics.utils.ops import segments2boxes, xywh2xyxy


def load_predictions(pred_path):

    with np.load(pred_path) as predictions:
        new_keys = {'boxes': 'bboxes', 'final_masks': 'masks', 'pred_class': 'cls', 'conf_scores': 'conf'}
        return {new_keys[key]: torch.from_numpy(value) for (key, value) in predictions.items()}

def load_ground_truth(label_path, h, w):
    
    classes, polygons = [], []
    ann = label_path.read_text().splitlines()

    for line in ann:
        temp_line = line.split()
        class_id = int(temp_line[0])
        polygon = np.array(temp_line[1:], dtype=np.float32).reshape(-1, 2)
        polygon *= [w, h]

        classes.append(class_id)
        polygons.append(polygon)

    classes = np.array(classes, dtype=np.int64)
    if len(polygons) == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
        masks = np.empty((0, h, w), dtype=np.uint8)
    else:
        boxes = segments2boxes(polygons)
        boxes = xywh2xyxy(boxes)
        masks = polygons2masks((h, w), polygons, color=1)

    return {key: torch.from_numpy(value) for (key, value) in zip(['bboxes', 'cls', 'masks'], [boxes, classes, masks])}

    
def evaluate(image_paths, predictions_dir, names):
    from ultralytics.models.yolo.segment.val import SegmentationValidator

    predictions_dir = Path(predictions_dir)
    validator = SegmentationValidator(save_dir=predictions_dir)
    metrics = validator.metrics
    metrics.names = names

    for image_path in image_paths:
        image_path = Path(image_path)
        predictions = load_predictions(predictions_dir / f"{image_path.stem}.npz")
        h, w = predictions["masks"].shape[-2:]
        label_path = Path(img2label_paths([image_path])[0])
        ground_truth = load_ground_truth(label_path, h, w)

        matches = validator._process_batch(predictions, ground_truth)
        target_cls = ground_truth["cls"].numpy()
        metrics.update_stats({
            **matches,
            "conf": predictions["conf"].numpy(),
            "pred_cls": predictions["cls"].numpy(),
            "target_cls": target_cls,
            "target_img": np.unique(target_cls),
            "im_name": image_path.name,
        })

    metrics.process()
    return {
        "box_map50": float(metrics.box.map50),
        "box_map50_95": float(metrics.box.map),
        "mask_map50": float(metrics.seg.map50),
        "mask_map50_95": float(metrics.seg.map),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["original", "augmented"], required=True)
    parser.add_argument("--backend", choices=["torch", "trt"], required=True)
    args = parser.parse_args()

    experiments = Path("data/processed/mvtec/yolo_format/experiments")
    image_paths = (experiments / "test.txt").read_text().splitlines()
    names = yaml.safe_load((experiments / args.experiment / "data.yaml").read_text())["names"]
    benchmark_dir = Path("outputs/deployment/yolo/workstation/benchmark")
    predictions_dir = benchmark_dir / args.experiment / args.backend

    metrics = evaluate(image_paths, predictions_dir, names)
    report = json.dumps(metrics, indent=4)
    (predictions_dir / "accuracy.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
