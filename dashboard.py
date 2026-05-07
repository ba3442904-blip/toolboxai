from flask import Flask, jsonify, send_file, Response, session, request, redirect, url_for
from functools import wraps
import os
import json
import shutil
import time
import threading
import traceback
import sys
import bcrypt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_loader
env_loader.load_env()

import toolcapture
import claude_check
import notify
import lid_monitor

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY")
if not app.secret_key:
    raise RuntimeError("FLASK_SECRET_KEY is not set — copy .env.example to .env and fill in values")

PASSWORD_HASH = os.environ.get("DASHBOARD_PASSWORD_HASH", "")


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not session.get("authenticated"):
            if request.path.startswith("/api/") or request.path.endswith(".jpg"):
                return Response("Unauthorized", status=401)
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

STATUS_PATH  = toolcapture.STATUS_PATH
RESULT_PATH  = toolcapture.RESULT_PATH
CAPTURE_PATH = toolcapture.CAPTURE_PATH
LOCK_PATH    = toolcapture.LOCK_PATH
REF_FULL     = claude_check.REF_FULL_PATH
REF_EMPTY    = claude_check.REF_EMPTY_PATH

# Load ONNX model once at startup
print("Loading ONNX model...", flush=True)
_session = toolcapture.load_model()
print("Model loaded.", flush=True)

# Calibrate socket size threshold from reference image
toolcapture.calibrate_socket_areas(_session)

_scan_running   = threading.Event()
_scan_lock      = threading.Lock()
_claude_running = threading.Event()
_claude_lock    = threading.Lock()
_claude_result  = None

# Lid monitor
_lid_monitor = lid_monitor.LidMonitor(_session, _scan_running, _scan_lock)
_lid_monitor.start()
print("Lid monitor started.", flush=True)


def _do_scan():
    try:
        status = toolcapture.run_scan(_session)
        notify.notify_missing_tools(
            status.get("missing", []),
            image_path=toolcapture.RESULT_PATH,
            source="manual scan",
        )
    except RuntimeError as e:
        print(f"[dashboard] Scan error: {e}", flush=True)
        try:
            with open(STATUS_PATH, "w") as f:
                json.dump({"timestamp": int(time.time()), "status": "ERROR",
                           "missing": [], "detected": [], "confidences": {}, "error": str(e)}, f)
        except Exception:
            pass
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        try:
            with open(STATUS_PATH, "w") as f:
                json.dump({"timestamp": int(time.time()), "status": "ERROR",
                           "missing": [], "detected": [], "confidences": {}, "error": err[-800:]}, f)
        except Exception:
            pass
    finally:
        _scan_running.clear()
        try:
            if os.path.exists(LOCK_PATH):
                os.remove(LOCK_PATH)
        except Exception:
            pass
        _lid_monitor.on_scan_complete()


def _do_claude_check():
    global _claude_result
    try:
        # Fresh capture so Claude always sees the current state
        # and the image display is guaranteed to update
        toolcapture.capture_only()
        _claude_result = claude_check.ask_claude()
        notify.notify_claude_result(_claude_result, image_path=toolcapture.CAPTURE_PATH)
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        _claude_result = {
            "timestamp": int(time.time()), "detected": [], "missing": [],
            "extra": [], "notes": f"Error: {err.strip().splitlines()[-1]}",
            "model": claude_check.MODEL, "used_refs": {"full": False, "empty": False}, "error": True,
        }
    finally:
        _claude_running.clear()


def load_status():
    if not os.path.exists(STATUS_PATH):
        return {"timestamp": None, "status": "NO DATA", "missing": [], "detected": [], "confidences": {}}
    with open(STATUS_PATH) as f:
        return json.load(f)


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    error = ""
    if request.method == "POST":
        pw = request.form.get("password", "")
        if PASSWORD_HASH and bcrypt.checkpw(pw.encode(), PASSWORD_HASH.encode()):
            session["authenticated"] = True
            return redirect(url_for("index"))
        error = "Wrong password"
    return Response("""<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Login — Toolbox AI</title>
  <style>
    body { font-family: Arial, sans-serif; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; background: #f5f5f5; }
    .login-card { background: #fff; border: 1px solid #ddd; border-radius: 12px; padding: 30px; width: 300px; text-align: center; }
    h1 { font-size: 22px; margin: 0 0 20px 0; }
    input[type=password] { width: 100%; padding: 10px; border: 1px solid #ccc; border-radius: 8px; font-size: 16px; box-sizing: border-box; margin-bottom: 12px; }
    button { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #ccc; background: #4a90d9; color: #fff; font-size: 16px; font-weight: 600; cursor: pointer; }
    button:hover { background: #3a7bc8; }
    .error { color: #dc3545; font-size: 14px; margin-bottom: 10px; }
  </style>
</head>
<body>
  <div class="login-card">
    <h1>Toolbox AI</h1>
    <div class="error">""" + error.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;") + """</div>
    <form method="POST">
      <input type="password" name="password" placeholder="Password" autofocus>
      <button type="submit">Log In</button>
    </form>
  </div>
</body>
</html>""", mimetype="text/html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── API ───────────────────────────────────────────────────────────────────────

@app.route("/api/status")
@login_required
def api_status():
    data = load_status()
    data["running"]          = _scan_running.is_set()
    data["claude_running"]   = _claude_running.is_set()
    data["claude"]           = _claude_result
    data["has_capture"]      = os.path.exists(CAPTURE_PATH)
    data["has_ref_full"]     = os.path.exists(REF_FULL)
    data["has_ref_empty"]    = os.path.exists(REF_EMPTY)
    data["lid_state"]        = _lid_monitor.state if _lid_monitor else None
    data["camera_available"] = toolcapture.camera_available()
    return jsonify(data)


@app.route("/result.jpg")
@login_required
def result_image():
    if os.path.exists(RESULT_PATH):
        return send_file(RESULT_PATH, mimetype="image/jpeg")
    return Response("No image yet", status=404)


@app.route("/capture.jpg")
@login_required
def capture_image():
    if os.path.exists(CAPTURE_PATH):
        return send_file(CAPTURE_PATH, mimetype="image/jpeg")
    return Response("No image yet", status=404)


@app.route("/reference_full.jpg")
@login_required
def ref_full_image():
    if os.path.exists(REF_FULL):
        return send_file(REF_FULL, mimetype="image/jpeg")
    return Response("No reference yet", status=404)


@app.route("/reference_empty.jpg")
@login_required
def ref_empty_image():
    if os.path.exists(REF_EMPTY):
        return send_file(REF_EMPTY, mimetype="image/jpeg")
    return Response("No reference yet", status=404)


@app.route("/api/run", methods=["POST"])
@login_required
def api_run():
    with _scan_lock:
        if _scan_running.is_set():
            return jsonify({"ok": False, "message": "Scan already running"}), 409
        _scan_running.set()
    with open(LOCK_PATH, "w") as f:
        f.write(str(int(time.time())))
    threading.Thread(target=_do_scan, daemon=True).start()
    return jsonify({"ok": True, "message": "Scan started"})


@app.route("/api/ask-claude", methods=["POST"])
@login_required
def api_ask_claude():
    if not os.path.exists(CAPTURE_PATH):
        return jsonify({"ok": False, "message": "No image to analyse — run a scan first"}), 400
    with _claude_lock:
        if _claude_running.is_set():
            return jsonify({"ok": False, "message": "Claude check already running"}), 409
        _claude_running.set()
    threading.Thread(target=_do_claude_check, daemon=True).start()
    return jsonify({"ok": True, "message": "Claude check started"})


@app.route("/api/set-reference/<which>", methods=["POST"])
@login_required
def api_set_reference(which):
    if which not in ("full", "empty"):
        return jsonify({"ok": False, "message": "Use 'full' or 'empty'"}), 400
    try:
        toolcapture.capture_only()
    except Exception as e:
        return jsonify({"ok": False, "message": f"Capture failed: {e}"}), 500
    dest = REF_FULL if which == "full" else REF_EMPTY
    shutil.copy(CAPTURE_PATH, dest)
    label = "full (all tools)" if which == "full" else "empty (no tools)"
    return jsonify({"ok": True, "message": f"Reference saved: {label}"})


# ── UI ────────────────────────────────────────────────────────────────────────

@app.route("/")
@login_required
def index():
    html = """<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Toolbox AI</title>
  <style>
    * { box-sizing: border-box; }
    body { font-family: Arial, sans-serif; padding: 14px; max-width: 600px; margin: 0 auto; background: #f5f5f5; }
    .card { background: #fff; border: 1px solid #ddd; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
    h1 { margin: 0 0 4px 0; font-size: 22px; }
    .poll-indicator { float: right; font-size: 11px; color: #4a90d9; font-weight: normal; }
    .status-banner { font-size: 20px; font-weight: bold; padding: 10px 14px; border-radius: 8px; margin-bottom: 10px; text-align: center; }
    .status-ok      { background: #d4edda; color: #155724; }
    .status-missing { background: #f8d7da; color: #721c24; }
    .status-error   { background: #fff3cd; color: #856404; }
    .status-nodata  { background: #e2e3e5; color: #383d41; }
    .status-running { background: #cce5ff; color: #004085; }
    .small { color: #666; font-size: 13px; margin-bottom: 10px; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; }
    button {
      padding: 10px 12px; border-radius: 10px; border: 1px solid #ccc;
      background: #f7f7f7; font-weight: 600; flex: 1; cursor: pointer; font-size: 14px; min-width: 100px;
    }
    button:disabled { opacity: 0.5; cursor: default; }
    button:hover:not(:disabled) { background: #e9e9e9; }
    .btn-claude { background: #f0f0ff; border-color: #a0a0e0; color: #3a3a8c; }
    .btn-claude:hover:not(:disabled) { background: #e4e4f8; }
    .btn-ref { font-size: 12px; padding: 7px 10px; font-weight: normal; flex: none; }
    .btn-ref-full  { border-color: #28a745; color: #28a745; }
    .btn-ref-empty { border-color: #dc3545; color: #dc3545; }
    .ref-status { font-size: 12px; color: #888; margin-top: 6px; }
    .ref-ok  { color: #28a745; }
    .ref-nil { color: #aaa; }
    .header-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; }
    .header-left { display: flex; align-items: center; gap: 10px; }
    .logout-btn { font-size: 12px; color: #888; text-decoration: none; padding: 4px 10px; border: 1px solid #ccc; border-radius: 6px; }
    .logout-btn:hover { background: #eee; color: #333; }
    .lid-badge { font-size: 11px; padding: 2px 8px; border-radius: 10px; font-weight: normal; }
    .lid-uncalibrated  { background: #e2e3e5; color: #383d41; }
    .lid-monitoring    { background: #d4edda; color: #155724; }
    .lid-lid_open      { background: #fff3cd; color: #856404; }
    .lid-waiting_close { background: #cce5ff; color: #004085; }
    .lid-scanning      { background: #f8d7da; color: #721c24; }
    .msg { margin-top: 8px; font-size: 13px; color: #555; min-height: 18px; }
    .section-title { font-weight: bold; margin-bottom: 6px; }
    ul { margin: 0; padding: 0 0 0 18px; }
    li { margin-bottom: 4px; font-size: 14px; }
    .tool-ok      { color: #155724; }
    .tool-missing { color: #721c24; }
    .confidence   { color: #999; font-size: 12px; margin-left: 6px; }
    .img-wrap { position: relative; margin-top: 8px; }
    .img-label { position: absolute; top: 8px; left: 8px; background: rgba(0,0,0,0.55); color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 6px; }
    img { width: 100%; border-radius: 10px; border: 1px solid #ddd; display: none; opacity: 1; transition: opacity 0.2s; }
    .claude-card { border-color: #a0a0e0; background: #f8f8ff; }
    .claude-header { display: flex; align-items: center; gap: 8px; font-weight: bold; margin-bottom: 8px; color: #3a3a8c; }
    .claude-badge { font-size: 11px; background: #3a3a8c; color: #fff; padding: 2px 7px; border-radius: 10px; font-weight: normal; }
    .claude-notes { font-size: 13px; color: #555; font-style: italic; margin-top: 8px; }
    .claude-time  { font-size: 12px; color: #999; margin-top: 4px; }
    .compare-row  { display: flex; gap: 12px; }
    .compare-col  { flex: 1; }
    .compare-col .section-title { font-size: 13px; color: #555; }
    hr { border: none; border-top: 1px solid #eee; margin: 10px 0; }
  </style>
</head>
<body>

  <!-- Status + Controls -->
  <div class="card">
    <div class="header-row">
      <div class="header-left">
        <h1 style="margin:0;">Toolbox AI</h1>
        <span class="lid-badge" id="lidBadge"></span>
        <span class="poll-indicator" id="pollIndicator"></span>
      </div>
      <a href="/logout" class="logout-btn">Log out</a>
    </div>
    <div class="status-banner status-nodata" id="statusBanner">Loading...</div>
    <div class="small" id="timeText"></div>
    <div class="row">
      <button id="runBtn" onclick="runScan()">Run Scan</button>
      <button id="claudeBtn" class="btn-claude" onclick="askClaude()" disabled>Ask Claude</button>
      <button onclick="refresh()">Refresh</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <button id="refFullBtn"  class="btn-ref btn-ref-full"  onclick="setRef('full')"  disabled>Save Full Ref</button>
      <button id="refEmptyBtn" class="btn-ref btn-ref-empty" onclick="setRef('empty')" disabled>Save Empty Ref</button>
    </div>
    <div class="ref-status" id="refStatus"></div>
    <div class="msg" id="msg"></div>
  </div>

  <!-- ONNX Results -->
  <div class="card">
    <div class="section-title">Missing tools <span style="font-size:11px;color:#999;font-weight:normal;">(ONNX)</span></div>
    <ul id="missingList"></ul>
  </div>
  <div class="card">
    <div class="section-title">Detected tools <span style="font-size:11px;color:#999;font-weight:normal;">(ONNX)</span></div>
    <ul id="detectedList"></ul>
  </div>

  <!-- Claude Results -->
  <div class="card claude-card" id="claudeCard" style="display:none;">
    <div class="claude-header">
      Claude's Opinion
      <span class="claude-badge" id="claudeModel"></span>
      <span id="claudeRefBadge" style="font-size:11px;color:#888;"></span>
    </div>
    <div class="compare-row">
      <div class="compare-col">
        <div class="section-title">Detected</div>
        <ul id="claudeDetected"></ul>
      </div>
      <div class="compare-col">
        <div class="section-title">Missing</div>
        <ul id="claudeMissing"></ul>
      </div>
    </div>
    <div id="claudeExtraWrap" style="display:none;margin-top:10px;">
      <hr>
      <div class="section-title" style="font-size:13px;color:#3a3a8c;">Also spotted</div>
      <ul id="claudeExtra"></ul>
    </div>
    <div class="claude-notes" id="claudeNotes"></div>
    <div class="claude-time" id="claudeTime"></div>
  </div>

  <!-- Image -->
  <div class="card">
    <div class="section-title">Latest image</div>
    <div class="img-wrap">
      <img id="img" alt="No image yet">
      <div class="img-label" id="imgLabel" style="display:none;"></div>
    </div>
  </div>

<script>
let lastTimestamp      = null;
let lastClaudeTimestamp = null;
let prevRunning        = false;
let prevClaudeRunning  = false;
let pollInterval       = null;
let currentlyFast      = null;

function fmt(name) {
  return name.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

// Fetch image as blob to bypass all browser/CDN caching
function loadImage(url, label) {
  const img = document.getElementById('img');
  const lbl = document.getElementById('imgLabel');
  img.style.opacity = '0.3';
  if (lbl) { lbl.textContent = label || ''; lbl.style.display = label ? 'block' : 'none'; }
  fetch(url + (url.includes('?') ? '&' : '?') + '_=' + Date.now(), { cache: 'no-store' })
    .then(r => r.ok ? r.blob() : Promise.reject())
    .then(blob => {
      const prev = img._blobUrl;
      img._blobUrl = URL.createObjectURL(blob);
      img.src = img._blobUrl;
      img.style.display = 'block';
      img.style.opacity = '1';
      if (prev) URL.revokeObjectURL(prev);
    })
    .catch(() => { img.style.display = 'none'; img.style.opacity = '1'; });
}

function setPolling(fast) {
  if (fast === currentlyFast) return;
  currentlyFast = fast;
  if (pollInterval) clearInterval(pollInterval);
  pollInterval = setInterval(refresh, fast ? 1500 : 8000);
  document.getElementById('pollIndicator').textContent = fast ? '● live' : '';
}

function renderList(elId, items, cls) {
  const el = document.getElementById(elId);
  el.innerHTML = '';
  if (!items || items.length === 0) {
    const li = document.createElement('li');
    li.className = 'tool-ok';
    li.textContent = 'None';
    el.appendChild(li);
    return;
  }
  items.forEach(t => {
    const li = document.createElement('li');
    li.className = cls;
    li.textContent = fmt(t);
    el.appendChild(li);
  });
}

async function refresh() {
  try {
    const res  = await fetch('/api/status');
    if (res.status === 401) { window.location.href = '/login'; return; }
    const data = await res.json();

    const banner    = document.getElementById('statusBanner');
    const runBtn    = document.getElementById('runBtn');
    const claudeBtn = document.getElementById('claudeBtn');

    const anyRunning = data.running || data.claude_running;

    if (data.running) {
      banner.textContent = 'Scanning...';
      banner.className   = 'status-banner status-running';
    } else if (data.camera_available === false && data.status !== 'OK') {
      banner.textContent = 'Camera Disconnected';
      banner.className   = 'status-banner status-error';
    } else if (data.status === 'OK') {
      banner.textContent = 'All Tools Present';
      banner.className   = 'status-banner status-ok';
    } else if (data.status === 'MISSING') {
      banner.textContent = 'Tools Missing';
      banner.className   = 'status-banner status-missing';
    } else if (data.status === 'ERROR') {
      banner.textContent = 'Scan Error';
      banner.className   = 'status-banner status-error';
    } else {
      banner.textContent = 'No Data';
      banner.className   = 'status-banner status-nodata';
    }

    runBtn.disabled    = data.running;
    runBtn.textContent = data.running ? 'Running...' : 'Run Scan';

    claudeBtn.disabled    = data.claude_running || data.running || !data.has_capture;
    claudeBtn.textContent = data.claude_running ? 'Asking Claude...' : 'Ask Claude';

    document.getElementById('refFullBtn').disabled  = data.running || data.claude_running;
    document.getElementById('refEmptyBtn').disabled = data.running || data.claude_running;

    // Reference status indicator
    const fullMark  = data.has_ref_full  ? '<span class="ref-ok">✓ full ref set</span>'  : '<span class="ref-nil">✗ full ref not set</span>';
    const emptyMark = data.has_ref_empty ? '<span class="ref-ok">✓ empty ref set</span>' : '<span class="ref-nil">✗ empty ref not set</span>';
    document.getElementById('refStatus').innerHTML = fullMark + ' &nbsp; ' + emptyMark;

    // Timestamp
    if (data.timestamp) {
      const d = new Date(data.timestamp * 1000);
      document.getElementById('timeText').textContent = 'Last scan: ' + d.toLocaleString();
    } else {
      document.getElementById('timeText').textContent = 'No scan yet';
    }

    // Image: ONNX scan result
    if (!data.running && data.timestamp &&
        (data.timestamp !== lastTimestamp || prevRunning)) {
      loadImage('/result.jpg', 'ONNX — annotated');
      lastTimestamp = data.timestamp;
    }

    // Image: Claude raw capture (different file, guaranteed visual change)
    if (!data.claude_running && data.claude &&
        (data.claude.timestamp !== lastClaudeTimestamp || prevClaudeRunning)) {
      loadImage('/capture.jpg', 'Claude — raw capture');
      lastClaudeTimestamp = data.claude.timestamp;
    }

    // ONNX lists
    renderList('missingList', data.missing, 'tool-missing');
    const detectedEl = document.getElementById('detectedList');
    detectedEl.innerHTML = '';
    if (!data.detected || data.detected.length === 0) {
      const li = document.createElement('li');
      li.textContent = 'None';
      detectedEl.appendChild(li);
    } else {
      data.detected.forEach(t => {
        const li = document.createElement('li');
        li.className = 'tool-ok';
        li.appendChild(document.createTextNode(fmt(t)));
        if (data.confidences && data.confidences[t] != null) {
          const conf = document.createElement('span');
          conf.className = 'confidence';
          conf.textContent = (data.confidences[t] * 100).toFixed(0) + '%';
          li.appendChild(conf);
        }
        detectedEl.appendChild(li);
      });
    }

    // Claude card
    if (data.claude) {
      const c = data.claude;
      document.getElementById('claudeCard').style.display = 'block';
      document.getElementById('claudeModel').textContent  = c.model || 'claude';

      // Show which references were used
      const refs = c.used_refs || {};
      const refParts = [];
      if (refs.full)  refParts.push('full ref');
      if (refs.empty) refParts.push('empty ref');
      document.getElementById('claudeRefBadge').textContent = refParts.length ? '(' + refParts.join(' + ') + ')' : '';

      renderList('claudeDetected', c.detected, 'tool-ok');
      renderList('claudeMissing',  c.missing,  'tool-missing');

      const extraWrap = document.getElementById('claudeExtraWrap');
      const extraList = document.getElementById('claudeExtra');
      extraList.innerHTML = '';
      if (c.extra && c.extra.length > 0) {
        extraWrap.style.display = 'block';
        c.extra.forEach(item => {
          const li = document.createElement('li');
          li.style.color = '#3a3a8c';
          li.textContent = item;
          extraList.appendChild(li);
        });
      } else {
        extraWrap.style.display = 'none';
      }

      document.getElementById('claudeNotes').textContent = c.notes || '';
      if (c.timestamp) {
        document.getElementById('claudeTime').textContent =
          'Checked: ' + new Date(c.timestamp * 1000).toLocaleString();
      }
    }

    // Lid state badge
    const lidBadge = document.getElementById('lidBadge');
    if (data.lid_state) {
      const labels = { UNCALIBRATED: 'Uncalibrated', MONITORING: 'Monitoring', LID_OPEN: 'Lid Open', WAITING_CLOSE: 'Closing...', SCANNING: 'Scanning' };
      lidBadge.textContent = labels[data.lid_state] || data.lid_state;
      lidBadge.className = 'lid-badge lid-' + data.lid_state.toLowerCase();
      lidBadge.style.display = 'inline';
    } else {
      lidBadge.style.display = 'none';
    }

    prevRunning       = data.running;
    prevClaudeRunning = data.claude_running;

    setPolling(anyRunning);

  } catch (e) {
    document.getElementById('statusBanner').textContent = 'Connection Error';
    document.getElementById('statusBanner').className   = 'status-banner status-error';
  }
}

async function runScan() {
  const msg = document.getElementById('msg');
  msg.textContent = 'Starting scan...';
  try {
    const res  = await fetch('/api/run', { method: 'POST' });
    const data = await res.json();
    msg.textContent = data.message || (res.ok ? 'Scan started' : 'Failed');
    if (res.ok) { setPolling(true); refresh(); }
  } catch (e) { msg.textContent = "Error: couldn't reach server"; }
}

async function askClaude() {
  const msg = document.getElementById('msg');
  msg.textContent = 'Sending image to Claude...';
  try {
    const res  = await fetch('/api/ask-claude', { method: 'POST' });
    const data = await res.json();
    msg.textContent = data.message || (res.ok ? 'Claude is thinking...' : 'Failed');
    if (res.ok) { setPolling(true); refresh(); }
  } catch (e) { msg.textContent = "Error: couldn't reach server"; }
}

async function setRef(which) {
  const msg = document.getElementById('msg');
  msg.textContent = 'Saving reference...';
  try {
    const res  = await fetch('/api/set-reference/' + which, { method: 'POST' });
    const data = await res.json();
    msg.textContent = data.message || (res.ok ? 'Saved' : 'Failed');
    if (res.ok) refresh();
  } catch (e) { msg.textContent = "Error: couldn't reach server"; }
}

// Unstick on mobile: refresh when tab becomes visible again
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) { refresh(); setPolling(currentlyFast !== null ? currentlyFast : false); }
});

refresh();
setPolling(false);
</script>
</body>
</html>"""
    return Response(html, mimetype="text/html")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)