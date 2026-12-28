import argparse
from pathlib import Path
import onnx
import onnxruntime
import numpy as np
import torch
import cv2 
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

EXPERIMENTS = Path("data/processed/mvtec/yolo_format/experiments") # TODO Harmonize with prepare_experiments


def check_model(onnx_path):
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    session = onnxruntime.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    input_data = session.get_inputs()
    output_data = session.get_outputs()
    print(f"Input: {input_data[0].name}, {input_data[0].shape} {input_data[0].type}")
    print("Output:", [(out_data.name, out_data.shape, out_data.type) for out_data in output_data])

    assert input_data[0].shape == [1, 3, 640, 640]
    assert output_data[0].shape == [1, 54, 8400]
    assert output_data[1].shape == [1, 32, 160, 160]

    return session

def preprocess(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_COLOR_BGR)
    resize = LetterBox(new_shape=(640, 640))
    image = resize(image=image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = np.transpose(image, (2, 0, 1)).astype(np.float32) / 255.
    image = image[np.newaxis, ...]

    return image



def compare_outputs(model, session, image):
    image_tensor = torch.from_numpy(image)

    with torch.inference_mode():
        out_torch = model(image_tensor)[0]

    input_name = session.get_inputs()[0].name
    out_onnx = session.run(None, input_feed = {input_name:image})

    for (a, b, name) in zip(out_torch, out_onnx, ['det', 'seg']):
        a = a.cpu().numpy()
        assert a.shape == b.shape

        diff = np.abs(a-b)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)

        print(f'{name} close? ', np.allclose(a, b, rtol=1e-4, atol=1e-5))
        print(f"max diff {max_diff}, mean diff: {mean_diff}")
  









def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=str, choices=['original', 'augmented'], 
                        required=True)
    args = parser.parse_args()


    weight_path_torch = Path('outputs/yolo11n_seg') / args.experiment / 'weights/best.pt'
    weights_path_onnx = (Path('outputs/deployment/yolo/onnx') / args.experiment).with_suffix('.onnx')

    model_torch = YOLO(weight_path_torch).model.cpu().float().eval()
    session = check_model(weights_path_onnx)

    with open(EXPERIMENTS / 'test.txt', "r") as f:
        file_content = f.read().splitlines()
        np.random.shuffle(file_content)
        image_path = file_content[0]

    print(image_path)
    image = preprocess(image_path)
    compare_outputs(model_torch, session, image)

if __name__ == '__main__':
    main()