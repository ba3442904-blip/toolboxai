"""
Lid monitor: continuous scanning with lid-open gating.

State machine:
  UNCALIBRATED --(initial auto-scan)--> MONITORING
  MONITORING:
    - every 3s: histogram check for lid open
    - every 60s: auto-scan → notify if tools changed → update reference
    - lid opens → LID_OPEN
  LID_OPEN:
    - every 3s: histogram check for lid close
    - debounced close → WAITING_CLOSE
    - timeout 120s → MONITORING (recovery)
  WAITING_CLOSE --(3s delay)--> auto-scan → MONITORING

Uses toolcapture.camera_lock for safe camera sharing with manual scans.
"""

import cv2
import numpy as np
import os
import time
import threading
import traceback

import toolcapture
import notify

# States
UNCALIBRATED = "UNCALIBRATED"
MONITORING = "MONITORING"
LID_OPEN = "LID_OPEN"
WAITING_CLOSE = "WAITING_CLOSE"
SCANNING = "SCANNING"

# Tuning
POLL_INTERVAL = 3.0          # seconds between frames (all states)
CHANGE_THRESHOLD = 0.55      # Bhattacharyya distance for "big change"
DEBOUNCE_COUNT = 3           # consecutive changed frames before transition
STABILIZE_COUNT = 3          # consecutive stable frames before lid considered closed
CLOSE_DELAY = 3.0            # seconds to wait after lid closes before scanning
MONITOR_WARMUP_FRAMES = 15   # warmup frames for monitoring captures
STUCK_TIMEOUT = 120.0        # seconds in LID_OPEN before recovery
SCAN_INTERVAL = 60.0         # seconds between periodic auto-scans
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CAMERA_BACKOFF_MIN = 10.0    # initial backoff when camera absent (seconds)
CAMERA_BACKOFF_MAX = 300.0   # max backoff between camera checks (seconds)


def _grab_frame():
    """Grab a single small frame from the camera. Returns grayscale or None."""
    with toolcapture.camera_lock:
        cap = toolcapture._open_camera()
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            for _ in range(MONITOR_WARMUP_FRAMES):
                cap.read()
            ret, frame = cap.read()
        finally:
            cap.release()
    if not ret or frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _compute_hist(gray):
    """Compute normalized histogram for a grayscale image."""
    hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
    cv2.normalize(hist, hist)
    return hist


def _hist_distance(hist1, hist2):
    """Bhattacharyya distance between two histograms. 0=identical, 1=max different."""
    return cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)


def _load_reference_from_capture():
    """Load capture.jpg and compute its histogram as the reference. Returns hist or None."""
    path = toolcapture.CAPTURE_PATH
    if not os.path.exists(path):
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Resize to match monitoring resolution
    gray = cv2.resize(gray, (FRAME_WIDTH, FRAME_HEIGHT))
    return _compute_hist(gray)


class LidMonitor:
    """
    Monitors the camera for lid open/close events.

    Starts in UNCALIBRATED state. Call on_scan_complete() after any successful
    scan to provide a reference image (from capture.jpg).
    """

    def __init__(self, session, scan_running, scan_lock):
        self._session = session
        self._scan_running = scan_running
        self._scan_lock = scan_lock
        self._state = UNCALIBRATED
        self._reference_hist = None
        self._debounce_count = 0
        self._stable_count = 0
        self._open_time = 0
        self._close_time = 0
        self._last_scan_time = 0
        self._thread = None
        self._stop = threading.Event()
        # Camera-absent backoff state
        self._camera_absent = False
        self._camera_backoff = CAMERA_BACKOFF_MIN
        self._camera_last_retry = 0.0

    @property
    def state(self):
        return self._state

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="lid-monitor")
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def _enter_camera_absent(self):
        """Enter camera-absent backoff mode. Logs once."""
        if not self._camera_absent:
            print("[lid_monitor] Camera unavailable, entering backoff", flush=True)
        self._camera_absent = True
        self._camera_last_retry = time.time()
        self._last_scan_time = time.time()  # prevent immediate re-trigger

    def _exit_camera_absent(self):
        """Exit camera-absent backoff mode when camera is reconnected."""
        print("[lid_monitor] Camera reconnected, resuming", flush=True)
        self._camera_absent = False
        self._camera_backoff = CAMERA_BACKOFF_MIN

    def on_scan_complete(self):
        """Called by dashboard after any successful scan to update the reference."""
        # Use _grab_frame() so reference matches the monitoring capture pipeline
        frame = _grab_frame()
        if frame is not None:
            self._reference_hist = _compute_hist(frame)
        else:
            # Fallback to capture.jpg if camera unavailable
            hist = _load_reference_from_capture()
            if hist is not None:
                self._reference_hist = hist
        if self._state == UNCALIBRATED:
            self._state = MONITORING
            print("[lid_monitor] Calibrated from scan, now MONITORING", flush=True)
        else:
            print("[lid_monitor] Reference updated from scan", flush=True)

    def _run(self):
        print("[lid_monitor] Running initial scan to calibrate", flush=True)
        try:
            self._do_auto_scan(source="startup")
        except Exception:
            print(f"[lid_monitor] Initial scan failed: {traceback.format_exc()}", flush=True)
            # Fall back to loading existing capture.jpg
            hist = _load_reference_from_capture()
            if hist is not None:
                self._reference_hist = hist
                self._state = MONITORING
                self._last_scan_time = time.time()
                print("[lid_monitor] Fell back to existing capture.jpg, now MONITORING", flush=True)
            elif not toolcapture.camera_available():
                self._enter_camera_absent()

        while not self._stop.is_set():
            try:
                self._tick()
            except Exception:
                print(f"[lid_monitor] Error: {traceback.format_exc()}", flush=True)
            time.sleep(POLL_INTERVAL)

    def _tick(self):
        # Skip if manual scan is running
        if self._scan_running.is_set():
            return

        # Camera-absent backoff: skip all processing until backoff expires
        if self._camera_absent:
            elapsed = time.time() - self._camera_last_retry
            if elapsed < self._camera_backoff:
                return  # still in backoff — silent
            # Backoff expired — check if camera is back
            if toolcapture.camera_available():
                self._exit_camera_absent()
                # If still uncalibrated, try initial scan again
                if self._state == UNCALIBRATED:
                    try:
                        self._do_auto_scan(source="reconnect")
                    except Exception:
                        print(f"[lid_monitor] Reconnect scan failed: {traceback.format_exc()}", flush=True)
                return
            else:
                # Still absent — double backoff
                self._camera_backoff = min(self._camera_backoff * 2, CAMERA_BACKOFF_MAX)
                self._camera_last_retry = time.time()
                print(f"[lid_monitor] Camera still absent, next retry in {self._camera_backoff:.0f}s", flush=True)
                return

        if self._state == UNCALIBRATED:
            return  # nothing to do, waiting for first scan
        elif self._state == MONITORING:
            self._tick_monitoring()
        elif self._state == LID_OPEN:
            self._tick_lid_open()
        elif self._state == WAITING_CLOSE:
            self._tick_waiting_close()
        elif self._state == SCANNING:
            self._tick_scanning()

    def _tick_monitoring(self):
        # Time for a periodic scan?
        if time.time() - self._last_scan_time >= SCAN_INTERVAL:
            self._do_auto_scan(source="periodic")
            return  # skip histogram check this tick (scan already captured)

        # Otherwise, quick histogram check for lid open
        frame = _grab_frame()
        if frame is None or self._reference_hist is None:
            return

        hist = _compute_hist(frame)
        dist = _hist_distance(self._reference_hist, hist)

        if dist > CHANGE_THRESHOLD:
            self._debounce_count += 1
            if self._debounce_count >= DEBOUNCE_COUNT:
                print(f"[lid_monitor] Lid opened (dist={dist:.3f})", flush=True)
                self._state = LID_OPEN
                self._open_time = time.time()
                self._debounce_count = 0
                self._stable_count = 0
        else:
            self._debounce_count = 0

    def _tick_lid_open(self):
        # Timeout recovery
        if time.time() - self._open_time > STUCK_TIMEOUT:
            print(f"[lid_monitor] WARNING: stuck in LID_OPEN for {STUCK_TIMEOUT:.0f}s, recovering to MONITORING", flush=True)
            # Re-grab reference from current frame since scene may have changed
            frame = _grab_frame()
            if frame is not None:
                self._reference_hist = _compute_hist(frame)
                print("[lid_monitor] Reference reset from current frame", flush=True)
            self._state = MONITORING
            self._stable_count = 0
            return

        frame = _grab_frame()
        if frame is None or self._reference_hist is None:
            return

        hist = _compute_hist(frame)
        dist = _hist_distance(self._reference_hist, hist)

        if dist < CHANGE_THRESHOLD:
            self._stable_count += 1
            if self._stable_count >= STABILIZE_COUNT:
                print(f"[lid_monitor] Lid closed (dist={dist:.3f})", flush=True)
                self._state = WAITING_CLOSE
                self._stable_count = 0
                self._close_time = time.time()
        else:
            self._stable_count = 0

    def _tick_waiting_close(self):
        if time.time() - self._close_time >= CLOSE_DELAY:
            self._state = SCANNING

    def _tick_scanning(self):
        self._do_auto_scan(source="lid close")
        self._state = MONITORING

    def _do_auto_scan(self, source="auto"):
        """Run an ONNX scan with pre-scan lid-open guard. Shared by all scan triggers."""
        # Pre-check: skip if camera is not connected
        if not toolcapture.camera_available():
            self._enter_camera_absent()
            return

        # Guard: check if lid appears open before scanning
        if self._reference_hist is not None:
            frame = _grab_frame()
            if frame is not None:
                hist = _compute_hist(frame)
                dist = _hist_distance(self._reference_hist, hist)
                if dist > CHANGE_THRESHOLD:
                    print(f"[lid_monitor] Pre-scan check: lid appears open (dist={dist:.3f}), skipping scan", flush=True)
                    self._state = LID_OPEN
                    self._open_time = time.time()
                    self._debounce_count = 0
                    self._stable_count = 0
                    return

        # Acquire scan lock
        with self._scan_lock:
            if self._scan_running.is_set():
                print(f"[lid_monitor] Manual scan in progress, skipping {source} scan", flush=True)
                return
            self._scan_running.set()

        try:
            print(f"[lid_monitor] Running {source} scan", flush=True)
            status = toolcapture.run_scan(self._session)
            notify.notify_missing_tools(
                status.get("missing", []),
                image_path=toolcapture.RESULT_PATH,
                source="",
            )
            self.on_scan_complete()
            self._last_scan_time = time.time()
        except RuntimeError as e:
            print(f"[lid_monitor] Scan error: {e}", flush=True)
            self._last_scan_time = time.time()
            if not toolcapture.camera_available():
                self._enter_camera_absent()
        except Exception:
            print(f"[lid_monitor] Scan error: {traceback.format_exc()}", flush=True)
            self._last_scan_time = time.time()
        finally:
            self._scan_running.clear()
