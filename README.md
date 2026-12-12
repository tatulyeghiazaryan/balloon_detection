# Real-Time Balloon Detection (GStreamer + ONNX Runtime + C++)

A low-latency, cross-platform C++ application for real-time YOLO balloon detection using GStreamer (`onnxinference`, `yolov8tensordec`) and OpenCV. Runs natively on **macOS** (Apple Silicon) and **Linux / Raspberry Pi** (`aarch64` / `x86_64`).

---

## Architecture Overview

```text
Camera Source (avfvideosrc / libcamerasrc / v4l2src)
       │
       ▼
queue (leaky=downstream, max-size-buffers=1)
       │
       ▼
videoconvert ! videoscale (add-borders=true)
       │
       ▼
video/x-raw,format=RGB,width=640,height=640
       │
       ▼
onnxinference (ONNX Runtime inference → attaches GstTensorMeta)
       │
       ▼
yolov8tensordec (NMS + box decoding → attaches GstAnalyticsRelationMeta)
       │
       ▼
appsink (max-buffers=1, drop=true, sync=false)
       │
       ▼
C++ OpenCV Loop (reads GstAnalyticsODMtd, draws bounding boxes, displays frames)
```

---

## Prerequisites & Environment Setup

### 1. GStreamer & Dependencies (`micromamba` / `conda-forge`)
Install GStreamer 1.24+ with `gst-plugins-bad` (built with ONNX Runtime and `tensordecoders`), `gst-plugins-good`, and OpenCV:

```bash
micromamba create -n gst-onnx -c conda-forge \
  gstreamer gst-plugins-base gst-plugins-good gst-plugins-bad \
  onnxruntime opencv cmake pkg-config cxx-compiler
micromamba activate gst-onnx
```

Verify that the required GStreamer plugins are available:

```bash
gst-inspect-1.0 onnxinference
gst-inspect-1.0 yolov8tensordec
```

### 2. Platform Camera Source Requirements
* **macOS:** Uses `avfvideosrc`. Grant camera permission to your terminal or IDE in **System Settings → Privacy & Security → Camera**.
* **Raspberry Pi (CSI Camera Module):** Uses `libcamerasrc` (`gstreamer1.0-libcamera`).
* **Linux (USB Webcam):** Uses `v4l2src` (`device=/dev/video0`).

---

## Model & Label Preparation

The application expects `./balloon_detection_model.onnx` and `./labels.txt` in the working directory from which the executable is launched.

### 1. Export Compatible ONNX Weights
`onnxinference` and `yolov8tensordec` require a standard YOLOv8-compatible detection head layout (`[1, 4 + num_classes, 8400]`, without baked-in end-to-end NMS) and an ONNX IR version supported by your GStreamer `libonnxruntime` build (IR ≤ 9 / opset 17 recommended).

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=17 simplify=True
mv best.onnx balloon_detection_model.onnx
```

If `onnxinference` requires a `.modelinfo` sidecar file, place `balloon_detection_model.modelinfo` alongside `balloon_detection_model.onnx`:

```ini
[modelinfo]
version=1.0

[images]
type=float32
dims=1,3,640,640
dims-order=nchw

[output0]
type=float32
dims=1,7,8400
```
*(Adjust `7` to `4 + num_classes` for your model.)*

### 2. Generate `labels.txt`
Create `labels.txt` with **one class name per line** in exact zero-based class ID order (with no trailing blank lines):

```bash
python3 -c '
import ast, onnx
m = onnx.load("balloon_detection_model.onnx")
meta = {p.key: p.value for p in m.metadata_props}
names = ast.literal_eval(meta["names"])
with open("labels.txt", "w") as f:
    for idx in sorted(names):
        f.write(f"{names[idx]}\n")
'
```

---

## Build Instructions

```bash
mkdir -p build && cd build
cmake ..
cmake --build . -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
```

---

## Usage

Ensure `balloon_detection_model.onnx` and `labels.txt` are present in your current working directory, then launch the binary:

```bash
./gst_yolo_live
```

* Press `q` or `ESC` in the OpenCV preview window (or send `SIGINT` / `Ctrl+C`) to stop the pipeline and exit cleanly.