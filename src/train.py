from pathlib import Path
import argparse
from ultralytics import YOLO
from prepare_experiments import EXPERIMENTS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, required=True, choices=['original', 'augmented'])
    parser.add_argument('--device', type=int, required=True, choices=[0, 1])
    args = parser.parse_args()

    data_path = EXPERIMENTS / args.experiment / "data.yaml"
    output_dir = Path('outputs/yolo11n_seg').absolute()

    model = YOLO("yolo11n-seg.pt")
    model.train(data=data_path, device=args.device, project=output_dir, name=args.experiment)


if __name__ == "__main__":
    main()




