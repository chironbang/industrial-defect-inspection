import argparse
from pathlib import Path
import tensorrt as trt
import numpy as np
import cv2
import torch
import yaml


def load_engine(engine_path):
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine_bytes = engine_path.read_bytes()
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    execution_context = engine.create_execution_context()

    return logger, runtime, engine, execution_context

def preprocess(image):
    
    h, w, c = image.shape
    r = min(640/w, 640/h)
    new_size = (round(w*r), round(h*r))
    resized_image = cv2.resize(image, new_size)

    (pad_w, pad_h) = 640 - new_size[0], 640 - new_size[1]
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    resized_image = cv2.copyMakeBorder(resized_image, top, bottom, left, right,
                                        cv2.BORDER_CONSTANT, value=(114, 114, 114))
    resized_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    resized_image = np.transpose(resized_image, (2, 0, 1)).astype(np.float32) / 255.
    resized_image = resized_image[np.newaxis, ...]

    resized_image = np.ascontiguousarray(resized_image)

    return resized_image, r, (left, top)

def allocate_buffers(engine, execution_context):
    outputs = []

    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        mode = engine.get_tensor_mode(name)
        shape = engine.get_tensor_shape(name)
        tensor = torch.empty(size=tuple(shape), dtype=torch.float32, device="cuda")
        if mode == trt.TensorIOMode.INPUT:
            input_tensor = tensor
        else:
            outputs.append(tensor)

        execution_context.set_tensor_address(name, tensor.data_ptr())

    return input_tensor, outputs

def infer_trt(execution_context, outputs):
    stream = torch.cuda.current_stream()
    execution_context.execute_async_v3(stream_handle=stream.cuda_stream)
    return outputs[0], outputs[1]

def infer(execution_context, input_tensor, outputs, image):

    input_tensor.copy_(torch.from_numpy(image))
    detection_out, mask_prototypes = infer_trt(execution_context, outputs)
    stream = torch.cuda.current_stream()
    stream.synchronize()
    detection_out = detection_out.cpu().numpy()
    mask_prototypes = mask_prototypes.cpu().numpy()

    return detection_out, mask_prototypes

def postprocess(detection_out, mask_prototypes, original_shape, r, padding, 
                conf_threshold=0.25, iou_threshold=0.7):
    detection_out = detection_out[0].T
    boxes = detection_out[:, :4]
    class_scores = detection_out[:, 4:22]
    mask_coefficients = detection_out[:, 22:54]

    pred_class = np.argmax(class_scores, axis=1)
    conf_scores = np.max(class_scores, axis=1)
    keep = conf_scores >= conf_threshold

    boxes = boxes[keep]
    pred_class = pred_class[keep]
    mask_coefficients = mask_coefficients[keep]
    conf_scores = conf_scores[keep]


    boxes[:, 0:2] = boxes[:, 0:2] - boxes[:, 2:4] / 2
    indices = cv2.dnn.NMSBoxesBatched(boxes, conf_scores, pred_class, 
                                      conf_threshold, iou_threshold)

    indices = np.asarray(indices, dtype=int).reshape(-1)
    boxes = boxes[indices]
    pred_class = pred_class[indices]
    mask_coefficients = mask_coefficients[indices]
    conf_scores = conf_scores[indices]

    mask_prototypes = mask_prototypes[0]
    c, h, w = mask_prototypes.shape
    masks = mask_coefficients @ mask_prototypes.reshape(c, -1)
    masks = masks.reshape(len(boxes), h, w)

    boxes[:, 2:4] = boxes[:, 0:2] + boxes[:, 2:4]

    cropped_masks = np.zeros((len(boxes), 640, 640), dtype=np.uint8)

    for i, box in enumerate(boxes):
        resized_mask = cv2.resize(masks[i], (640, 640), interpolation=cv2.INTER_LINEAR)
        resized_mask = resized_mask > 0
        clipped_box = np.ceil(np.clip(box, 0, 640)).astype(int)
        x1, y1, x2, y2 = clipped_box
        cropped_masks[i, y1:y2, x1:x2] = resized_mask[y1:y2, x1:x2]


    left, top = padding
    original_h, original_w = original_shape[:2]
    boxes[:, 0::2] -= left
    boxes[:, 1::2] -= top
    boxes = boxes / r

    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, original_w)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, original_h)

    new_w = round(original_w * r)
    new_h = round(original_h * r)

    unpadded_masks = cropped_masks[:, top:(top+new_h), left:(left+new_w)]

    final_masks = np.zeros((len(boxes), original_h, original_w), dtype=np.uint8)

    for i, mask in enumerate(unpadded_masks):
        final_masks[i] = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)

    return boxes, pred_class, conf_scores, final_masks

def draw_predictions(image, boxes, pred_class, conf_scores, masks, names):
    image_copy = image.copy()
    colors = [
        (0, 255, 0),      # Green
        (0, 0, 255),      # Red
        (255, 0, 0),      # Blue
        (0, 255, 255),    # Yellow
        (255, 0, 255),    # Magenta
        (255, 255, 0),    # Cyan
        (0, 165, 255),    # Orange
        (128, 0, 128),    # Purple
        (203, 192, 255),  # Pink
        (128, 255, 0),    # Spring green
    ]

    for i, mask in enumerate(masks):
        color = colors[i % len(colors)]
        image_copy[mask==1] = color
    image_copy = cv2.addWeighted(image_copy, 0.4, image, 0.6, 0)

    for i, (box, class_id, score) in enumerate(zip(boxes, pred_class, conf_scores)):
        color = colors[i % len(colors)]
        box = np.round(box).astype(np.int32)
        x1, y1, x2, y2 = box
        cv2.rectangle(image_copy, (x1, y1), (x2, y2), color, 2)
        text = f"{names[class_id]} {score:.2f}"
        cv2.putText(image_copy, text, (x1, max(y1 -10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return image_copy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['original', 'augmented'], 
                        type=str, required=True)
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--device', choices=[0, 1], type=int, default=0)
    args = parser.parse_args()

    output_path = Path('outputs/deployment/yolo/workstation')
    engine_path = (output_path / args.experiment).with_suffix('.engine')
    data_yaml_path = Path('data/processed/mvtec/yolo_format/experiments') / args.experiment / 'data.yaml'
    pred_path = output_path / 'predictions' / args.experiment
    pred_path.mkdir(parents=True, exist_ok=True)

    names = yaml.safe_load(data_yaml_path.read_text())['names']

    torch.cuda.set_device(args.device)
    logger, runtime, engine, execution_context = load_engine(engine_path)
    input_tensor, outputs = allocate_buffers(engine, execution_context)

    image = cv2.imread(args.image, cv2.IMREAD_COLOR_BGR)

    resized_image, r, padding = preprocess(image)
    detection_out, mask_prototypes = infer(execution_context, input_tensor, outputs, resized_image)
    boxes, pred_class, conf_scores, final_masks = postprocess(detection_out, mask_prototypes, 
                                                              image.shape, r, padding)
    ann_image = draw_predictions(image, boxes, pred_class, conf_scores, final_masks, names)

    ann_image_path = pred_path / Path(args.image).name
    saved = cv2.imwrite(ann_image_path, ann_image)
    if saved:
        print(ann_image_path)


if __name__ == '__main__':
    main()