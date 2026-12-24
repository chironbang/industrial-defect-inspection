from pathlib import Path

import cv2
from pycocotools.coco import COCO

ROOT = Path("data/processed/mvtec")
OUTPUT = ROOT / "yolo_format"


def polygon(mask, offset=(0, 0), image_shape=None):
    height, width = mask.shape if image_shape is None else image_shape[:2]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Each COCO annotation represents one connected region.
    contour, = contours
    points = contour.reshape(-1, 2)
    if len(points) < 3:
        raise ValueError("A YOLO polygon needs at least three points")
    return (points + offset + 0.5) / [width, height]


def write_labels(path, instances):
    with path.open("w") as file:
        for class_id, points in instances:
            coords = " ".join(f"{value:.8f}" for value in points.ravel())
            print(class_id, coords, file=file)


def main():
    coco = COCO(ROOT / "coco_format/annotations/instances.json")
    classes = {i: cat["name"] for i, cat in sorted(coco.cats.items()) if cat["name"] != "good"}
    class_ids = {category: index for index, category in enumerate(classes)}

    OUTPUT.mkdir(parents=True, exist_ok=True)
    images = OUTPUT / "images"
    if not images.is_symlink():
        images.symlink_to("../images", target_is_directory=True)
    (OUTPUT / "classes.txt").write_text("\n".join(classes.values()) + "\n")

    for image_id, image in coco.imgs.items():
        label = (OUTPUT / "labels" / image["file_name"]).with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        instances = [(class_ids[ann["category_id"]], polygon(coco.annToMask(ann)))
                     for ann in coco.imgToAnns[image_id]]
        write_labels(label, instances)


if __name__ == "__main__":
    main()
