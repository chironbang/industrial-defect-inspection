import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, choices=['original', 'augmented'], required=True)
    parser.add_argument('--device', type=int, choices=[0, 1], default=0)

    args = parser.parse_args()

    weights_path = Path('outputs/yolo11n_seg') / args.experiment / 'weights/best.pt'
    output_path = Path('outputs/deployment/yolo/onnx')
    output_path.mkdir(parents=True, exist_ok=True)
    onnx_export_path = (output_path / args.experiment).with_suffix('.onnx')

    model = YOLO(weights_path)
    onnx_out = model.export(format='onnx', imgsz=640, batch=1, dynamic=False, 
                            nms=False, simplify=True, device=args.device)
    onnx_out = Path(onnx_out).rename(onnx_export_path)
    print(onnx_out)


if __name__ == '__main__':
    main()
