import yaml

from split_dataset import ROOT

YOLO = ROOT.absolute()
EXPERIMENTS = YOLO / "experiments"


def read_images(split):
    lines = (YOLO / f"{split}.txt").read_text().splitlines()
    # Preserve the images/ symlink so Ultralytics can locate the matching labels/.
    return [YOLO / line for line in lines]


def write_list(path, images):
    path.write_text("".join(f"{image}\n" for image in images))


def main():
    config = yaml.safe_load((YOLO / "data.yaml").read_text())
    train = read_images("train")
    val = read_images("val")
    test = read_images("test")
    original = [path for path in train if path.is_relative_to(YOLO / "images")]

    EXPERIMENTS.mkdir(exist_ok=True)
    write_list(EXPERIMENTS / "test.txt", test)
    for name, images in [("original", original), ("augmented", train)]:
        folder = EXPERIMENTS / name
        folder.mkdir(exist_ok=True)
        write_list(folder / "train.txt", images)
        write_list(folder / "val.txt", val)

        config["path"] = str(folder)
        config["test"] = "../test.txt"
        settings = yaml.safe_dump(config, sort_keys=False)
        (folder / "data.yaml").write_text(settings)
        print(f"{name}: {len(images)} train, {len(val)} val, {len(test)} test")


if __name__ == "__main__":
    main()
