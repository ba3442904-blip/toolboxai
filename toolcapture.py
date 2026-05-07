import cv2
import numpy as np
import onnxruntime as ort
import os
import glob as _glob
import json
import time
import shutil
import traceback
import threading

camera_lock = threading.Lock()

# --- CONFIG ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model/best.onnx")
CAPTURE_PATH = os.path.join(BASE_DIR, "capture.jpg")
RESULT_PATH = os.path.join(BASE_DIR, "result.jpg")
STATIC_PATH = os.path.join(BASE_DIR, "static/latest.jpg")
STATUS_PATH = os.path.join(BASE_DIR, "status.json")
LOCK_PATH = "/tmp/toolbox_ai_running.lock"

CAMERA_DEVICE = os.environ.get("CAMERA_DEVICE", "")

# --- CAMERA DISCOVERY ---

_camera_available_cache = None   # (bool, timestamp)
_CAMERA_CACHE_TTL = 5.0


def _find_usb_camera():
    """Return path to USB camera device, or None if not connected.

    Checks the known symlink first, then falls back to scanning
    /dev/v4l/by-id/ for any usb-*-video-index0 entry.
    """
    if os.path.exists(CAMERA_DEVICE):
        return CAMERA_DEVICE
    by_id = "/dev/v4l/by-id"
    if os.path.isdir(by_id):
        matches = _glob.glob(os.path.join(by_id, "usb-*-video-index0"))
        if matches:
            return matches[0]
    return None


def camera_available():
    """Return True if a USB camera is connected (cached for 5s)."""
    global _camera_available_cache
    now = time.time()
    if _camera_available_cache is not None:
        val, ts = _camera_available_cache
        if now - ts < _CAMERA_CACHE_TTL:
            return val
    result = _find_usb_camera() is not None
    _camera_available_cache = (result, now)
    return result


def _open_camera():
    """Open USB camera if connected, with V4L2 backend hint.

    Returns an unopened VideoCapture (isOpened() == False) when no USB camera
    is found, avoiding noisy GStreamer/V4L2 probing of invalid paths.
    """
    path = _find_usb_camera()
    if path is None:
        return cv2.VideoCapture()  # unopened — .isOpened() == False, no log noise
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap

CONF_THRESHOLD = 0.60
NMS_THRESHOLD = 0.45
CAMERA_WARMUP_FRAMES = 40
IMG_SIZE = 640

CLASS_NAMES = [
    "flathead_screwdriver",
    "needle_nose_pliers",
    "phillips_screwdriver",
    "socket_3_8",
    "socket_9_16",
    "socket_wrench",
]
EXPECTED_TOOLS = set(CLASS_NAMES)
SOCKET_CLASSES = {"socket_3_8", "socket_9_16"}
SOCKET_3_8_IDX = CLASS_NAMES.index("socket_3_8")
SOCKET_9_16_IDX = CLASS_NAMES.index("socket_9_16")
SOCKET_RECLASS_MIN_CONF = 0.30
REFERENCE_PATH = os.path.join(BASE_DIR, "reference_full.jpg")

# Module-level calibration state (set by calibrate_socket_areas)
_socket_area_threshold = None


# --- HELPERS ---

def compute_iou(box_a, box_b):
    """Compute IoU between two boxes in [x, y, w, h] format."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y2 = min(box_a[1] + box_a[3], box_b[1] + box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0

def letterbox(image, new_size=640, color=(114, 114, 114)):
    h, w = image.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (nw, nh))
    pad_w, pad_h = new_size - nw, new_size - nh
    left, top = pad_w // 2, pad_h // 2
    padded = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left,
        cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, left, top


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --- CAPTURE ONLY ---

def capture_only():
    """Capture a single frame from the camera and save as capture.jpg. No inference."""
    with camera_lock:
        cap = _open_camera()
        if not cap.isOpened():
            raise RuntimeError("Camera unavailable (USB camera not connected)")
        try:
            for _ in range(CAMERA_WARMUP_FRAMES):
                cap.read()
            ret, img = cap.read()
        finally:
            cap.release()
    if not ret or img is None:
        raise RuntimeError("Failed to capture frame from camera")
    cv2.imwrite(CAPTURE_PATH, img)
    return CAPTURE_PATH


# --- MODEL ---

def load_model():
    """Load and return the ONNX inference session. Call once at startup."""
    return ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])


# --- INFERENCE ---

def _detect_on_image(session, img):
    """
    Run inference on a BGR image. Returns (detected_tools, kept_detections).
    detected_tools: dict name -> confidence
    kept_detections: list of (name, conf, [x,y,w,h], raw_scores)
    """
    orig_h, orig_w = img.shape[:2]

    # Preprocess
    img_lb, scale, pad_x, pad_y = letterbox(img, IMG_SIZE)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    img_input = img_rgb.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))[np.newaxis]

    # Infer
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: img_input})[0][0].T

    # Parse detections
    boxes, scores, class_ids, raw_class_scores = [], [], [], []
    for row in output:
        x, y, w, h = row[:4]
        class_scores = sigmoid(row[4:])
        class_id = int(np.argmax(class_scores))
        conf = float(class_scores[class_id])
        if conf < CONF_THRESHOLD:
            continue
        x = (x - pad_x) / scale
        y = (y - pad_y) / scale
        w /= scale
        h /= scale
        x1 = max(0, int(x - w / 2))
        y1 = max(0, int(y - h / 2))
        x2 = min(orig_w, int(x + w / 2))
        y2 = min(orig_h, int(y + h / 2))
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(conf)
        class_ids.append(class_id)
        raw_class_scores.append(class_scores.copy())

    # Per-class NMS
    detected_tools = {}  # name -> best confidence
    kept_detections = []  # (name, conf, box, raw_scores)
    for cls in range(len(CLASS_NAMES)):
        idxs = [i for i, c in enumerate(class_ids) if c == cls]
        if not idxs:
            continue
        keep = cv2.dnn.NMSBoxes(
            [boxes[i] for i in idxs], [scores[i] for i in idxs],
            CONF_THRESHOLD, NMS_THRESHOLD
        )
        if len(keep) == 0:
            continue
        for k in keep.flatten():
            i = idxs[k]
            name = CLASS_NAMES[cls]
            conf = scores[i]
            if name not in detected_tools or conf > detected_tools[name]:
                detected_tools[name] = round(conf, 3)
            kept_detections.append((name, conf, boxes[i], raw_class_scores[i]))

    # Cross-class NMS for socket classes
    socket_dets = [(n, c, b, r) for n, c, b, r in kept_detections if n in SOCKET_CLASSES]
    socket_dets.sort(key=lambda d: d[1], reverse=True)
    suppressed = set()
    for i in range(len(socket_dets)):
        if i in suppressed:
            continue
        for j in range(i + 1, len(socket_dets)):
            if j in suppressed:
                continue
            if compute_iou(socket_dets[i][2], socket_dets[j][2]) > NMS_THRESHOLD:
                suppressed.add(j)
                sup_name = socket_dets[j][0]
                remaining = [d for k, d in enumerate(socket_dets)
                             if d[0] == sup_name and k not in suppressed]
                if not remaining:
                    detected_tools.pop(sup_name, None)
                else:
                    detected_tools[sup_name] = round(max(d[1] for d in remaining), 3)
    suppressed_boxes = {id(socket_dets[s][2]) for s in suppressed}
    kept_detections = [d for d in kept_detections if id(d[2]) not in suppressed_boxes]

    # Size-based socket reclassification
    if _socket_area_threshold is not None:
        for i, (name, conf, box, raw_scores) in enumerate(kept_detections):
            if name not in SOCKET_CLASSES:
                continue
            area = box[2] * box[3]
            if name == "socket_3_8" and area > _socket_area_threshold:
                alt_score = float(raw_scores[SOCKET_9_16_IDX])
                if alt_score >= SOCKET_RECLASS_MIN_CONF:
                    print(f"[reclass] {name} -> socket_9_16 (area={area}, threshold={_socket_area_threshold:.0f}, alt_score={alt_score:.3f})", flush=True)
                    detected_tools.pop(name, None)
                    new_name = "socket_9_16"
                    detected_tools[new_name] = round(alt_score, 3)
                    kept_detections[i] = (new_name, alt_score, box, raw_scores)
            elif name == "socket_9_16" and area <= _socket_area_threshold:
                alt_score = float(raw_scores[SOCKET_3_8_IDX])
                if alt_score >= SOCKET_RECLASS_MIN_CONF:
                    print(f"[reclass] {name} -> socket_3_8 (area={area}, threshold={_socket_area_threshold:.0f}, alt_score={alt_score:.3f})", flush=True)
                    detected_tools.pop(name, None)
                    new_name = "socket_3_8"
                    detected_tools[new_name] = round(alt_score, 3)
                    kept_detections[i] = (new_name, alt_score, box, raw_scores)

    return detected_tools, kept_detections


def calibrate_socket_areas(session):
    """
    Run inference on reference_full.jpg to measure socket bounding box areas.
    Sets _socket_area_threshold to the geometric mean of the two areas.
    Returns the threshold, or None if calibration fails.
    """
    global _socket_area_threshold

    if not os.path.exists(REFERENCE_PATH):
        print("[calibrate] reference_full.jpg not found, skipping", flush=True)
        return None

    img = cv2.imread(REFERENCE_PATH)
    if img is None:
        print("[calibrate] Failed to read reference_full.jpg", flush=True)
        return None

    detected_tools, kept_detections = _detect_on_image(session, img)

    area_3_8 = None
    area_9_16 = None
    for name, conf, box, raw_scores in kept_detections:
        a = box[2] * box[3]
        if name == "socket_3_8" and (area_3_8 is None or a > area_3_8):
            area_3_8 = a
        elif name == "socket_9_16" and (area_9_16 is None or a > area_9_16):
            area_9_16 = a

    if area_3_8 is None or area_9_16 is None:
        print(f"[calibrate] Could not find both sockets in reference (3/8={area_3_8}, 9/16={area_9_16})", flush=True)
        return None

    threshold = np.sqrt(area_3_8 * area_9_16)
    _socket_area_threshold = threshold
    print(f"[calibrate] socket_3_8 area={area_3_8}, socket_9_16 area={area_9_16}, threshold={threshold:.0f}", flush=True)
    return threshold


# --- SCAN ---

def run_scan(session):
    """
    Capture image, run inference, write results.
    Returns status dict. Does not manage lock files.
    """
    # Camera capture
    with camera_lock:
        cap = _open_camera()
        if not cap.isOpened():
            raise RuntimeError("Camera unavailable (USB camera not connected)")
        try:
            for _ in range(CAMERA_WARMUP_FRAMES):
                cap.read()
            ret, img = cap.read()
        finally:
            cap.release()

    if not ret or img is None:
        raise RuntimeError("Failed to capture frame from camera")

    cv2.imwrite(CAPTURE_PATH, img)

    detected_tools, kept_detections = _detect_on_image(session, img)

    # Draw bounding boxes
    for name, conf, box, raw_scores in kept_detections:
        x, y, w, h = box
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            img, f"{name} {conf:.2f}", (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
        )

    missing = sorted(EXPECTED_TOOLS - set(detected_tools))

    cv2.imwrite(RESULT_PATH, img)
    shutil.copy(RESULT_PATH, STATIC_PATH)

    status = {
        "timestamp": int(time.time()),
        "status": "OK" if not missing else "MISSING",
        "missing": missing,
        "detected": sorted(detected_tools.keys()),
        "confidences": detected_tools,
    }
    with open(STATUS_PATH, "w") as f:
        json.dump(status, f)

    return status


# --- CLI ENTRY POINT ---

if __name__ == "__main__":
    import sys

    with open(LOCK_PATH, "w") as lf:
        lf.write(str(int(time.time())))

    try:
        sess = load_model()
        calibrate_socket_areas(sess)
        result = run_scan(sess)
        print("\n===== FINAL RESULT =====")
        if result["status"] == "OK":
            print("ALL TOOLS PRESENT")
        else:
            for t in result["missing"]:
                print(f"MISSING: {t}")
        print("========================")
        print("Detected:", result["detected"])
        print("Wrote status.json and result.jpg")
    except Exception:
        err = traceback.format_exc()
        print(err)
        try:
            with open(STATUS_PATH, "w") as f:
                json.dump({
                    "timestamp": int(time.time()),
                    "status": "ERROR",
                    "missing": [], "detected": [], "confidences": {},
                    "error": err[-800:],
                }, f)
        except Exception:
            pass
        sys.exit(1)
    finally:
        try:
            if os.path.exists(LOCK_PATH):
                os.remove(LOCK_PATH)
        except Exception:
            pass