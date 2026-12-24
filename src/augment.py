from collections import defaultdict
from math import ceil
from pathlib import Path
from random import Random

import cv2
import numpy as np
from pycocotools.coco import COCO

from convert2yolo import OUTPUT as YOLO, ROOT, polygon, write_labels
from split_dataset import SEED

ROTATION = {"tile": 180, "wood": 180, "toothbrush": 10, "zipper": 5}
PAD = 5
PLACEMENT_ATTEMPTS = 30
# Representative width/height pairs from each training patch area quartile.
SIZES = {
    "tile": [(231, 242), (243, 399), (347, 377), (547, 812)],
    "wood": [(55, 48), (85, 93), (154, 163), (567, 363)],
    "toothbrush": [(29, 32), (51, 53), (129, 74), (289, 290)],
    "zipper": [(108, 114), (165, 128), (216, 147), (187, 288)],
}


def read_split(split, group):
    lines = (YOLO / "splits" / split / f"{group}.txt").read_text().splitlines()
    return [Path(line) for line in lines]


def read_image(path):
    return cv2.imread(str(YOLO / path), cv2.IMREAD_UNCHANGED)


def defect_patch(image, annotations, coco):
    height, width = image.shape[:2]
    xs, ys, ws, hs = np.array([ann["bbox"] for ann in annotations], dtype=int).T
    x = max(0, xs.min() - PAD)
    y = max(0, ys.min() - PAD)
    right = min(width, (xs + ws).max() + PAD)
    bottom = min(height, (ys + hs).max() + PAD)
    crop = np.s_[y:bottom, x:right]
    masks = [coco.annToMask(ann)[crop] for ann in annotations]
    return image[crop], masks, x


def position(obj, shape, size, rng, source_x=None):
    height, width = shape[:2]
    w, h = size
    left, right = 0, width - w
    top, bottom = 0, height - h
    # Brush centers estimated from 1024px training backgrounds.
    if obj == "toothbrush":
        left = max(left, 430 - w // 2)
        right = min(right, 590 - w // 2)
        top = max(top, 140 - h // 2)
        bottom = min(bottom, 860 - h // 2)
    elif obj == "zipper" and source_x is not None:
        left = right = min(max(0, source_x), right)
    return rng.randint(left, right), rng.randint(top, bottom)


def normal_patch(image, obj, rng):
    w, h = rng.choice(SIZES[obj])
    x, y = position(obj, image.shape, (w, h), rng)
    return image[y:y + h, x:x + w], [], x


def transform(patch, masks, obj, rng):
    h, w = patch.shape[:2]
    angle = rng.uniform(-ROTATION[obj], ROTATION[obj])
    scale = rng.uniform(0.95, 1.05)
    center = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)

    # Expand the canvas so rotation keeps all four corners.
    scaled_cos, scaled_sin = abs(matrix[0, :2])
    new_width = ceil(scaled_cos * w + scaled_sin * h)
    new_height = ceil(scaled_sin * w + scaled_cos * h)
    matrix[:, 2] += [(new_width - w) / 2, (new_height - h) / 2]
    size = (new_width, new_height)

    pixels = cv2.warpAffine(patch, matrix, size)
    rectangle = np.ones((h, w), np.uint8)
    footprint = cv2.warpAffine(rectangle, matrix, size, flags=cv2.INTER_NEAREST)
    transformed_masks = []
    for mask in masks:
        rotated_mask = cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
        transformed_masks.append(rotated_mask)
    return pixels, transformed_masks, footprint


def free_position(occupied, obj, size, source_x, rng):
    w, h = size
    for _ in range(PLACEMENT_ATTEMPTS):
        x, y = position(obj, occupied.shape, size, rng, source_x)
        if not occupied[y:y + h, x:x + w].any():
            return x, y
    return None


def place_patch(image, occupied, obj, patch, rng):
    pixels, masks, source_x = patch
    sigma = rng.uniform(0.3, 0.7)
    blurred = cv2.GaussianBlur(pixels, (3, 3), sigma)
    transformed = transform(blurred, masks, obj, rng)
    fallback = (blurred, masks, np.ones(pixels.shape[:2], np.uint8))

    for candidate, regions, footprint in (transformed, fallback):
        h, w = candidate.shape[:2]
        if h > image.shape[0] or w > image.shape[1]:
            continue
        # Rotation can disconnect a thin region that needs one YOLO polygon.
        if any(cv2.connectedComponents(mask)[0] != 2 for mask in regions):
            continue
        aligned_x = source_x + (pixels.shape[1] - w) // 2
        location = free_position(occupied, obj, (w, h), aligned_x, rng)
        if location is None:
            continue

        x, y = location
        crop = np.s_[y:y + h, x:x + w]
        cv2.copyTo(candidate, footprint, image[crop])
        occupied[crop] = True
        return [polygon(mask, location, image.shape) for mask in regions]
    return None


def paste(image, obj, patches, rng):
    occupied = np.zeros(image.shape[:2], dtype=bool)
    polygons = []
    skipped = 0
    for patch in patches:
        placed = place_patch(image, occupied, obj, patch, rng)
        if placed is None:
            skipped += 1
        else:
            polygons.extend(placed)
    return polygons, skipped


def save(split, name, image, polygons, class_id=None):
    path = Path("augmented/images") / split / f"{name}.png"
    label = YOLO / "augmented/labels" / split / f"{name}.txt"
    if not cv2.imwrite(str(YOLO / path), image):
        raise OSError(f"Could not save {path}")
    instances = [(class_id, points) for points in polygons]
    write_labels(label, instances)
    return path


def select_groups(name, annotations, rng):
    if name.endswith("_combined"):
        return [annotations]
    count = rng.randint(1, min(3, len(annotations)))
    selected = rng.sample(annotations, count)
    return [[ann] for ann in selected]


def augment(split, count, coco, annotations_by_path, classes, rng):
    for folder in ("images", "labels"):
        (YOLO / "augmented" / folder / split).mkdir(parents=True, exist_ok=True)
    defective = read_split(split, "defective")
    normals = read_split(split, "normal")
    templates = defaultdict(list)
    for path in defective:
        annotations = annotations_by_path[path]
        category_id = annotations[0]["category_id"]
        name = coco.cats[category_id]["name"]
        templates[name].append(path)

    backgrounds = defaultdict(list)
    background_paths = read_split(split, "backgrounds")
    for path in background_paths:
        backgrounds[path.parent.name].append(path)

    generated = []
    skipped = 0
    for name, sources in templates.items():
        obj = sources[0].parent.name
        class_id = classes.index(name)
        for i in range(count):
            index = i % len(sources)
            if index == 0:
                rng.shuffle(sources)
            path = sources[index]
            source = read_image(path)
            groups = select_groups(name, annotations_by_path[path], rng)
            patches = [defect_patch(source, group, coco) for group in groups]
            background = rng.choice(backgrounds[obj])
            image = read_image(background)
            polygons, missed = paste(image, obj, patches, rng)
            if not polygons:
                raise ValueError(f"No defect pasted from {path}")
            skipped += missed
            output = save(split, f"{name}_aug_{i:03}", image, polygons, class_id)
            generated.append(output)

    for i, path in enumerate(normals):
        obj = path.parent.name
        donors = [p for p in normals if p.parent == path.parent and p != path]
        donor = rng.choice(donors)
        image = read_image(path)
        source = read_image(donor)
        patch = normal_patch(source, obj, rng)
        paste(image, obj, [patch], rng)
        output = save(split, f"{obj}_good_aug_{i:03}", image, [])
        generated.append(output)
    print(f"{split}: {len(generated)} generated, {skipped} patches skipped")
    return defective + normals + generated


def main():
    rng = Random(SEED)
    coco = COCO(ROOT / "coco_format/annotations/instances.json")
    annotations = {}
    for image_id, image in coco.imgs.items():
        path = Path("images") / image["file_name"]
        annotations[path] = coco.imgToAnns[image_id]
    classes = (YOLO / "classes.txt").read_text().splitlines()
    splits = {
        "train": augment("train", 100, coco, annotations, classes, rng),
        "val": augment("val", 50, coco, annotations, classes, rng),
        "test": read_split("test", "defective") + read_split("test", "normal"),
    }
    for split, paths in splits.items():
        (YOLO / f"{split}.txt").write_text("".join(f"./{p.as_posix()}\n" for p in paths))
        print(f"{split}: {len(paths)} total images")

    config = f"path: {YOLO.absolute()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames:\n"
    config += "".join(f"  {i}: {name}\n" for i, name in enumerate(classes))
    (YOLO / "data.yaml").write_text(config)


if __name__ == "__main__":
    main()
