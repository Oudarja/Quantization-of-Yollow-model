import cv2
import time
import numpy as np
import onnxruntime as ort
import psutil
import csv
import os
import pynvml as nvml

# ==============================
# CONFIG
# ==============================
VIDEO_PATH = "test.webm"

MODELS = {
    "FP32": "models/yolov8n.onnx",
    "DYNAMIC_INT8": "models/dynamic_quantized.onnx",
    "STATIC_INT8": "models/static_quantized.onnx"
}

INPUT_NAME = "images"
IMG_SIZE = 640
SAVE_VIDEO = True


# ==============================
# PREPROCESS (same as inference.py)
# ==============================
def preprocess(frame):
    x = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    x = x.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = np.expand_dims(x, axis=0)
    return x


# ==============================
# POSTPROCESS (FIXED YOLOv8 STYLE)
# ==============================
def postprocess(outputs, frame, conf_thres=0.35, iou_thres=0.35):
    img_h, img_w = frame.shape[:2]

    preds = np.squeeze(outputs[0])
    preds = np.transpose(preds)  # (8400, 84)

    boxes, scores, class_ids = [], [], []

    x_factor = img_w / IMG_SIZE
    y_factor = img_h / IMG_SIZE

    for i in range(preds.shape[0]):
        class_scores = preds[i][4:]
        max_score = np.max(class_scores)

        if max_score >= conf_thres:
            class_id = np.argmax(class_scores)

            x, y, w, h = preds[i][0:4]

            left = int((x - w / 2) * x_factor)
            top = int((y - h / 2) * y_factor)
            width = int(w * x_factor)
            height = int(h * y_factor)

            boxes.append([left, top, width, height])
            scores.append(float(max_score))
            class_ids.append(class_id)

    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)

    return boxes, scores, class_ids, indices


# ==============================
# DRAW FUNCTION
# ==============================

# for each bounding box, draw rectangle and label
# expects: boxes = [[x,y,w,h], ...], scores = [0.9, ...], class_ids = [0, ...], indices = [[0], [1], ...]
# each bounding box showing class_id and score
def draw(frame, boxes, scores, class_ids, indices):
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            score = scores[i]
            cls = class_ids[i]

            cv2.rectangle(frame,
                          (x, y),
                          (x + w, y + h),
                          (0, 255, 0), 2)

            label = f"{cls} {score:.2f}"
            cv2.putText(frame, label,
                        (x, max(0, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2)
    return frame


# ==============================
# CPU BENCHMARK
# ==============================
def run_model_cpu(name, model_path):
    print(f"\n🚀 CPU: {name}")

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    cap = cv2.VideoCapture(VIDEO_PATH)

    process = psutil.Process(os.getpid())

    frame_count = 0
    total_time = 0

    cpu_usage = []
    ram_usage = []

    out = None
    if SAVE_VIDEO:
        os.makedirs("results", exist_ok=True)
        out = cv2.VideoWriter(
            f"results/{name}_cpu.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            20.0,
            (IMG_SIZE, IMG_SIZE)
        )

    # warmup
    for _ in range(5):
        ret, frame = cap.read()
        if ret:
            session.run(None, {INPUT_NAME: preprocess(frame)})

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        inp = preprocess(frame)

        start = time.perf_counter()
        outputs = session.run(None, {INPUT_NAME: inp})
        end = time.perf_counter()

        total_time += (end - start)
        frame_count += 1

        cpu_usage.append(psutil.cpu_percent())
        ram_usage.append(process.memory_info().rss / (1024 * 1024))

        boxes, scores, class_ids, indices = postprocess(outputs, frame)
        frame = draw(frame, boxes, scores, class_ids, indices)

        if out:
            out.write(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))

    cap.release()
    if out:
        out.release()

    return {
        "model": name,
        "fps": frame_count / total_time if total_time else 0,
        "cpu": np.mean(cpu_usage),
        "ram": np.mean(ram_usage)
    }


# ==============================
# GPU BENCHMARK
# ==============================
def run_model_gpu(name, model_path):
    print(f"\n🚀 GPU: {name}")

    nvml.nvmlInit()
    handle = nvml.nvmlDeviceGetHandleByIndex(0)

    session = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider"])
    cap = cv2.VideoCapture(VIDEO_PATH)

    process = psutil.Process(os.getpid())

    frame_count = 0
    total_time = 0

    gpu_usage = []
    gpu_mem = []
    ram_usage = []

    out = None
    if SAVE_VIDEO:
        os.makedirs("results", exist_ok=True)
        out = cv2.VideoWriter(
            f"results/{name}_gpu.mp4",
            cv2.VideoWriter_fourcc(*"mp4v"),
            20.0,
            (IMG_SIZE, IMG_SIZE)
        )

    # warmup
    for _ in range(5):
        ret, frame = cap.read()
        if ret:
            session.run(None, {INPUT_NAME: preprocess(frame)})

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        inp = preprocess(frame)

        start = time.perf_counter()
        outputs = session.run(None, {INPUT_NAME: inp})
        end = time.perf_counter()

        total_time += (end - start)
        frame_count += 1

        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        mem = nvml.nvmlDeviceGetMemoryInfo(handle)

        gpu_usage.append(util.gpu)
        gpu_mem.append(mem.used / (1024 * 1024))
        ram_usage.append(process.memory_info().rss / (1024 * 1024))

        boxes, scores, class_ids, indices = postprocess(outputs, frame)
        frame = draw(frame, boxes, scores, class_ids, indices)

        if out:
            out.write(cv2.resize(frame, (IMG_SIZE, IMG_SIZE)))

    cap.release()
    if out:
        out.release()

    nvml.nvmlShutdown()

    return {
        "model": name,
        "fps": frame_count / total_time if total_time else 0,
        "gpu_util": np.mean(gpu_usage),
        "gpu_mem": np.mean(gpu_mem),
        "ram": np.mean(ram_usage)
    }


# ==============================
# MAIN
# ==============================
def main():
    cpu_results = []
    gpu_results = []

    for name, path in MODELS.items():
        r = run_model_cpu(name, path)
        if r:
            cpu_results.append(r)

    with open("results/benchmark_cpu.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "fps", "cpu", "ram"])
        writer.writeheader()
        writer.writerows(cpu_results)

    print("\n✅ CPU done")

    for name, path in MODELS.items():
        r = run_model_gpu(name, path)
        if r:
            gpu_results.append(r)

    with open("results/benchmark_gpu.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "fps", "gpu_util", "gpu_mem", "ram"])
        writer.writeheader()
        writer.writerows(gpu_results)

    print("\n✅ GPU done")


if __name__ == "__main__":
    main()