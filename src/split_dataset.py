from collections import defaultdict
from pathlib import Path
from random import Random

ROOT = Path("data/processed/mvtec/yolo_format")
SEED = 42


def main():
    rng = Random(SEED)
    defects = defaultdict(list)
    normals = defaultdict(list)
    splits = {name: defaultdict(list) for name in ("train", "val", "test")}

    for image in sorted((ROOT / "images").glob("*/*.png")):
        path = image.relative_to(ROOT)
        label = (ROOT / "labels" / image.parent.name / image.name).with_suffix(".txt")
        fields = label.read_text().split()
        if fields:
            # All regions in an MVTec image share one defect class.
            defects[int(fields[0])].append(path)
        else:
            normals[image.parent.name].append(path)

    for images in defects.values():
        rng.shuffle(images)
        n = len(images)
        test_size = 10 if n >= 15 else (n + 1) // 2
        val_size = max(2, round(0.2 * (n - test_size)))
        val_end = test_size + val_size
        splits["test"]["defective"].extend(images[:test_size])
        splits["val"]["defective"].extend(images[test_size:val_end])
        splits["train"]["defective"].extend(images[val_end:])

    for images in normals.values():
        sample = rng.sample(images, 60)
        train, val, test = sample[:40], sample[40:50], sample[50:]
        splits["train"]["backgrounds"].extend(train)
        splits["val"]["backgrounds"].extend(val)
        splits["train"]["normal"].extend(train[:10])
        splits["val"]["normal"].extend(val[:5])
        splits["test"]["normal"].extend(test)

    for split, groups in splits.items():
        folder = ROOT / "splits" / split
        folder.mkdir(parents=True, exist_ok=True)
        for name, paths in groups.items():
            file = folder / f"{name}.txt"
            file.write_text("".join(f"{path.as_posix()}\n" for path in paths))
            print(f"{split}/{file.name}: {len(paths)}")


if __name__ == "__main__":
    main()
