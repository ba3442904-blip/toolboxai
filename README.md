# Toolbox AI

Computer vision tool detection system using YOLOv8 (ONNX) with a Flask web dashboard. Monitors a toolbox via USB camera, detects 6 hand tools, and alerts via Telegram when tools go missing.

**Live demo**: [toolboxai.uk](https://toolboxai.uk)

## Features

- **Real-time ONNX detection** — YOLOv8 model detects 6 tool classes with bounding boxes and confidence scores
- **Claude vision verification** — Secondary AI check using Anthropic Claude API with reference image comparison
- **Automatic lid monitoring** — Histogram-based lid open/close detection triggers auto-scans
- **Telegram notifications** — Alerts on tool state changes with annotated images
- **Web dashboard** — Mobile-friendly UI with live status, scan controls, and image display
- **Password-protected** — bcrypt authentication for the dashboard

## Tool Classes

| Tool | Class Name |
|------|-----------|
| Flathead Screwdriver | `flathead_screwdriver` |
| Needle Nose Pliers | `needle_nose_pliers` |
| Phillips Screwdriver | `phillips_screwdriver` |
| 3/8" Socket | `socket_3_8` |
| 9/16" Socket | `socket_9_16` |
| Socket Wrench | `socket_wrench` |

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/YOUR_USERNAME/toolbox-ai.git
cd toolbox-ai
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys and credentials
```

Generate a dashboard password hash:
```bash
python3 set_password.py
# Paste the output into .env as DASHBOARD_PASSWORD_HASH
```

### 3. Run

```bash
python3 dashboard.py
```

Dashboard will be available at `http://localhost:5000`.

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | For Claude checks | Anthropic API key |
| `FLASK_SECRET_KEY` | Yes | Random string for session encryption |
| `DASHBOARD_PASSWORD_HASH` | Yes | bcrypt hash from `set_password.py` |
| `TELEGRAM_BOT_TOKEN` | Optional | Telegram bot token for notifications |
| `TELEGRAM_CHAT_ID` | Optional | Telegram chat ID for notifications |
| `CAMERA_DEVICE` | Optional | Camera device path (auto-detects USB cameras if not set) |

## Architecture

```
USB Camera → toolcapture.py (ONNX inference) → status.json + result.jpg
                                              → notify.py (Telegram)
                                              → dashboard.py (Flask UI)
           → claude_check.py (Claude API)     → notify.py (Telegram)
           → lid_monitor.py (auto-scan on lid open/close)
```

### File Overview

| File | Purpose |
|------|---------|
| `dashboard.py` | Flask web server, authentication, API endpoints, HTML UI |
| `toolcapture.py` | ONNX inference pipeline, camera capture, NMS, bounding boxes |
| `lid_monitor.py` | Histogram-based lid open/close detection, auto-scan triggers |
| `claude_check.py` | Claude vision API integration with reference image comparison |
| `notify.py` | Telegram notification service with state-change detection |
| `env_loader.py` | `.env` file parser (handles bcrypt `$` characters) |
| `set_password.py` | Interactive bcrypt password hash generator |
| `model/best.onnx` | YOLOv8 ONNX model (13 MB, 6 classes) |

## Optional: Systemd Service (Linux)

To run as a service on boot:

```bash
sudo cp toolbox-dashboard.service /etc/systemd/system/
# Edit the service file to match your paths
sudo systemctl daemon-reload
sudo systemctl enable toolbox-dashboard
sudo systemctl start toolbox-dashboard
```

## Optional: Cloudflare Tunnel

To expose the dashboard publicly via Cloudflare Tunnel, install `cloudflared` and configure a tunnel pointing to `http://localhost:5000`.

## Dataset

Training images are in `dataset/` (340 images across 6 classes, ~44 MB). Not included in the git repo — download separately or train your own model.
