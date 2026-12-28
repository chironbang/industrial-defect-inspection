from pathlib import Path
import torch
import time
import numpy as np
import cv2
from inference import preprocess, postprocess, infer_trt, load_engine, allocate_buffers
import argparse
import json
from ultralytics import YOLO


def infer_torch(model, input_tensor):
    with torch.inference_mode():
        out = model(input_tensor)[0]
    detection_out, mask_prototypes = out

    return detection_out, mask_prototypes 


def benchmark(image, backend, input_tensor, model=None,
              execution_context=None, outputs=None, conf_threshold=0.25):

    
    start_gpu = torch.cuda.Event(enable_timing=True)
    end_gpu = torch.cuda.Event(enable_timing=True)

    start_cpu = time.perf_counter()
    image_pre, r, padding = preprocess(image)
    input_tensor.copy_(torch.from_numpy(image_pre))

    start_gpu.record()
    if backend == 'torch':
        detections, mask_prototypes = infer_torch(model, input_tensor)
    else:
        detections, mask_prototypes = infer_trt(execution_context, outputs)
    end_gpu.record()
    end_gpu.synchronize()

    detections, mask_prototypes = detections.cpu().numpy(), mask_prototypes.cpu().numpy()
    boxes, pred_class, conf_scores, final_masks = postprocess(detections, mask_prototypes, 
                                                              image.shape, r, padding, conf_threshold=conf_threshold)

    end_cpu = time.perf_counter()
    gpu_elapsed_time = start_gpu.elapsed_time(end_gpu)
    e2e_latency = (end_cpu - start_cpu) * 1000

    return e2e_latency, gpu_elapsed_time, boxes, pred_class, conf_scores, final_masks


def run_benchmark(image_paths, backend, input_tensor, model=None, execution_context=None, 
                  outputs=None, warmup=20, measure=True, output_dir=None, free_memory_before=None):

    conf_threshold = 0.25 if measure else 0.001 #TODO improve the measure/conf_threshold handling
    if measure:
        image_1 = cv2.imread(image_paths[0], cv2.IMREAD_COLOR_BGR)
        for i in range(warmup):
            __ = benchmark(image_1, backend, input_tensor, model, execution_context, outputs)
        free_memory_after, _ = torch.cuda.mem_get_info()
        gpu_mem = (free_memory_before - free_memory_after) / 1024**2
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
    gpu_latencies, e2e_latencies = [], []


    for image_path in image_paths:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR_BGR)        
        e2e_latency, gpu_latency, boxes, pred_class, conf_scores, final_masks = benchmark(image, backend, input_tensor, model, execution_context, outputs, conf_threshold=conf_threshold)
        if not measure:
            save_predictions(output_dir, image_path, boxes, pred_class, conf_scores, final_masks)
        gpu_latencies.append(gpu_latency)
        e2e_latencies.append(e2e_latency)

    if measure:
        mean_gpu_latency = np.mean(gpu_latencies)
        std_gpu_latency = np.std(gpu_latencies)
        mean_e2e_latency = np.mean(e2e_latencies)
        std_e2e_latency = np.std(e2e_latencies)

        throughput = 1000 / mean_e2e_latency
        return {'gpu_latency_mean_ms': mean_gpu_latency, 'gpu_latency_std_ms': std_gpu_latency, 'e2e_latency_mean_ms': mean_e2e_latency,
                'e2e_latency_std_ms': std_e2e_latency, 'throughput_fps': throughput, 'gpu_memory_mib': gpu_mem}



def save_predictions(output_dir, image_path, boxes, pred_class, conf_scores, final_masks):
    file_name = (output_dir / Path(image_path).stem).with_suffix('.npz')
    np.savez_compressed(file_name, boxes=boxes, pred_class=pred_class, conf_scores=conf_scores, final_masks=final_masks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['original', 'augmented'], type=str, required=True)
    parser.add_argument('--backend', choices=['torch', 'trt'], type=str, required=True)
    parser.add_argument('--device', choices=[0, 1], type=int, default=0)
    args = parser.parse_args()

    weights_path = Path('outputs/yolo11n_seg/') / args.experiment / 'weights/best.pt'
    output_root_path = Path('outputs/deployment/yolo/workstation')
    engine_path = (output_root_path / args.experiment).with_suffix('.engine')
    test_path = Path('data/processed/mvtec/yolo_format/experiments/test.txt')
    output_dir = output_root_path / 'benchmark' / args.experiment / args.backend
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = test_path.read_text().splitlines()
    torch.cuda.set_device(args.device)
    free_memory_before, _ = torch.cuda.mem_get_info()
    model, execution_context, outputs = None, None, None

    if args.backend == 'torch':
        model = YOLO(weights_path).model.cuda().float().eval()
        input_tensor = torch.empty((1, 3, 640, 640), device='cuda')

    if args.backend == 'trt':
        logger, runtime, engine, execution_context = load_engine(engine_path)
        input_tensor, outputs = allocate_buffers(engine, execution_context)

    metrics_dict = run_benchmark(image_paths, args.backend, input_tensor, model, execution_context, 
                  outputs, warmup=20, measure=True, output_dir=output_dir, free_memory_before=free_memory_before)
    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(metrics_dict, f, indent=4)
    print(metrics_dict)

    __ = run_benchmark(image_paths, args.backend, input_tensor, model, execution_context, outputs, measure=False, output_dir=output_dir)
        
if __name__ == '__main__':
    main()
    


