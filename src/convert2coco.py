import json
import os
from pathlib import Path

import cv2
import datumaro as dm
import numpy as np
from pycocotools import mask as coco_mask

CATEGORIES = ("tile", "toothbrush", "wood", "zipper")
RAW = Path("data/raw/mvtec")
OUTPUT = Path("data/processed/mvtec")


def split_instances(annotations, label_ids):
    instances = []
    for ann in annotations:
        label = label_ids[ann.label]
        if ann.type != dm.AnnotationType.mask:
            instances.append(ann.wrap(label=label))
            continue

        count, components = cv2.connectedComponents(ann.image.astype(np.uint8), connectivity=8)
        for index in range(1, count):
            binary = np.asfortranarray(components == index, dtype=np.uint8)
            instances.append(dm.RleMask(rle=coco_mask.encode(binary), label=label))
    return instances


def main():
    labels = dm.LabelCategories()
    good = labels.add("good")
    items = []
    for category in CATEGORIES:
        source = dm.Dataset.import_from(str(RAW / category), "mvtec_segmentation")
        classes = source.categories()[dm.AnnotationType.label]
        label_ids = [
            good if c.name == "good" else labels.add(f"{category}_{c.name}", parent=category)
            for c in classes
        ]
        folder = OUTPUT / "images" / category
        folder.mkdir(parents=True, exist_ok=True)
        for item in source:
            image = Path(item.media.path)
            link = folder / f"{category}_{item.subset}_{image.parent.name}_{image.name}"
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(image, folder))
            annotations = split_instances(item.annotations, label_ids)
            items.append(item.wrap(
                id=f"{category}/{link.stem}", subset="all", annotations=annotations
            ))

    dataset = dm.Dataset.from_iterable(items, categories={dm.AnnotationType.label: labels})
    output = OUTPUT / "coco_format"
    dataset.export(str(output), "coco_instances", segmentation_mode="mask", save_media=False)
    exported = output / "annotations/instances_all.json"
    # Datumaro marks all RLE masks as crowds, including individual regions.
    coco = json.loads(exported.read_text())
    for ann in coco["annotations"]:
        ann["iscrowd"] = 0
    exported.write_text(json.dumps(coco))
    exported.replace(exported.with_name("instances.json"))


if __name__ == "__main__":
    main()
