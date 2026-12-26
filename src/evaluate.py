import argparse
from pathlib import Path
from ultralytics import YOLO
from prepare_experiments import EXPERIMENTS
import cv2
import numpy as np
from ultralytics.data.utils import img2label_paths


   

def draw_ground_truth(image, label_path, names):
    image_copy = image.copy()
    h, w = image.shape[:2]
    ann = label_path.read_text().splitlines()
    green_color = (0, 255, 0)

    for line in ann:
        temp_line = line.split()
        class_id, polygon = int(temp_line[0]), np.asarray(temp_line[1:], dtype=np.float32)
        polygon = polygon.reshape(-1, 2)
        polygon = ([w, h] * polygon).astype(np.int32)

        cv2.fillPoly(image_copy, [polygon], green_color)
        x, y, box_w, box_h = cv2.boundingRect(polygon)
        cv2.rectangle(image_copy, (x, y), (x + box_w - 1, y + box_h - 1), green_color, 2)
        cv2.putText(image_copy, names[class_id], (x, max(y - 10, 20)),
                    	cv2.FONT_HERSHEY_SIMPLEX, 0.6, green_color, 2)
    final_image = cv2.addWeighted(image_copy, 0.4, image, 0.6, 0)
    return final_image

def predict(model, source, output_dir, device):
    output_dir.mkdir(exist_ok=True, parents=True)
    results = model.predict(source=source, device=device, stream=True, save=False)

    for result in results:
        label_path = Path(img2label_paths([result.path])[0])
        gt_ann_image = draw_ground_truth(result.orig_img, label_path, result.names)
        pred_ann_image = result.plot()
        concat_image = cv2.hconcat([gt_ann_image, pred_ann_image])
        cv2.imwrite(output_dir / result.path.split('/')[-1], concat_image)





def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, required=True, choices=['original', 'augmented'])
    parser.add_argument('--device', type=int, choices=[0, 1], default=0)

    args = parser.parse_args()

    data_path = EXPERIMENTS / args.experiment / 'data.yaml'
    weights_path = Path('outputs/yolo11n_seg/') / args.experiment / 'weights/best.pt'
    output_dir = Path('outputs/yolo11n_seg/test').absolute()
    val_source = EXPERIMENTS / args.experiment / 'val.txt'
    test_source = EXPERIMENTS / 'test.txt'
    predictions_dir = Path('outputs/yolo11n_seg/predictions') / args.experiment

    model = YOLO(weights_path)

    # predict and plot with ultralytics
    metrics = model.val(data=data_path, split='test', device=args.device, project=output_dir,
                        name=args.experiment, plots=True)

    # predict and plot bb and masks for each image for val and test sets
    predict(model, val_source, predictions_dir / 'val', args.device)
    predict(model, test_source, predictions_dir / 'test', args.device)


if __name__ == '__main__':
    main()
