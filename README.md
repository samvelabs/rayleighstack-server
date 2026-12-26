# RayleighStack PC Offload Server

Streams cropped raw Bayer / YUV / JPEG bursts from the **RayleighStack** Android app to your PC over **USB (`adb reverse`)** or **same-LAN Wi-Fi**, runs multi-frame super-resolution on GPU (NVIDIA CUDA / AMD ROCm via PyTorch, with CPU fallback), and returns a float16 linear HDR base + reference frame `F₀` to the phone.

## Installation

1. **Python 3.10+** is required.
2. Install **PyTorch** matching your GPU (CUDA, ROCm, or CPU) from [pytorch.org](https://pytorch.org/get-started/locally/).
3. Install dependencies (or editable package):
   ```bash
   pip install -r requirements.txt
   # Or install the CLI command `rayleighstack-server`:
   pip install -e .
   ```
4. Verify your compute device:
   ```bash
   python3 rayleighstack_server.py --health
   ```

## Quick Start

### Option 1: USB Cable (Fastest, zero latency)
- **Linux / macOS:** `bash start_usb.sh`
- **Windows:** `start_usb.bat`
- For USB-only security (no LAN listener), pass `--host 127.0.0.1` to `rayleighstack_server.py` after running `adb reverse tcp:8765 tcp:8765`.

On the phone: open **Advanced Settings → PC Offload**, toggle ON, tap **USB (`127.0.0.1`)**, tap **Test**, then press **STACK**.

### Option 2: Same Wi-Fi Network (Auto-Discovery)
```bash
python3 rayleighstack_server.py
```
On the phone: open **Advanced Settings → PC Offload**, toggle ON, and tap **Find PC** (uses UDP port `8766` on your local network) — or enter the printed LAN IP manually and tap **Test**.

> Allow TCP port `8765` (and UDP `8766` for auto-discovery) through your OS firewall if needed. Only run the LAN listener on a trusted private network.

## Options

| Flag | Description |
| :--- | :--- |
| `--host <ip>` | Bind address (default: `0.0.0.0`; use `127.0.0.1` for USB-only) |
| `--port <port>` | TCP server port (default: `8765`) |
| `--discovery-port <port>` | UDP LAN discovery port (default: `8766`) |
| `--no-discovery` | Disable UDP LAN discovery responder |
| `--cpu` | Force CPU mode even when a GPU is available |
| `--save-burst` | Record raw bursts, calibration, and `diagnostics.json` to `--capture-dir` (OFF by default) |
| `--capture-dir <path>` | Output directory when `--save-burst` is enabled (default: `pc_captures`) |
| `--replay <session_dir>` | Re-run stacking offline on a previously saved burst |
| `--mode MOON_FAST\|PRECISION` | Override stacking mode during `--replay` |
| `--zoom <int>` | Override target linear zoom during `--replay` |
| `--health` | Print JSON backend diagnostics and exit |
| `--version` | Print server and protocol version and exit |

## Recording & Offline Replay

Burst recording is **off by default** so disk usage stays predictable. Enable it when tuning or collecting test data:
```bash
python3 rayleighstack_server.py --save-burst
```
Each session writes `manifest.json`, `calibration.npz`, `raw_frames.bin`, `frames_meta.jsonl`, `stacked_final.png`, `stacked_final_16bit.png`, `reference_f0.png`, and `diagnostics.json` under `pc_captures/<timestamp>_<mode>_<fmt>_<crop>_<N>f/`. Replay any saved burst offline:
```bash
python3 rayleighstack_server.py --replay pc_captures/<session_dir> --mode PRECISION --zoom 64
```
