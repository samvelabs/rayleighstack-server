#!/usr/bin/env python3
"""
RayleighStack PC Offload Server (AMD ROCm / CUDA GPU + Multi-Core CPU).

Receives cropped raw Bayer / YUV / JPEG bursts streamed directly from the RayleighStack
Android app over USB (`adb reverse tcp:8765 tcp:8765`) or LAN Wi-Fi, runs the full
super-resolution pipeline on GPU, optionally saves every raw burst + diagnostics for
offline inspection and tuning, and returns a 16-bit-fidelity float16 HDR base + F0
reference back to the phone.

Usage:
  python3 rayleighstack_server.py                # listen on 0.0.0.0:8765 (+ UDP :8766 discovery)
  python3 rayleighstack_server.py --save-burst   # also record bursts to pc_captures/
  python3 rayleighstack_server.py --health       # inspect GPU / PyTorch backend
  python3 rayleighstack_server.py --replay pc_captures/<session_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Protocol Constants ("RSTK" v1, big-endian type:u8 + len:u32 + payload)
# -----------------------------------------------------------------------------
MSG_HELLO = 0x01
MSG_FRAME = 0x02
MSG_FINISH = 0x03
MSG_CANCEL = 0x04
MSG_CALIBRATION = 0x05

MSG_PROGRESS = 0x10
MSG_RESULT = 0x11
MSG_ERROR = 0x12
MSG_PROBE_OK = 0x14

MAX_OUTPUT_DIM = 4096
MAX_CROP_DIM = 2048
MAX_FRAMES = 2048
MAX_PACKET_BYTES = 128 * 1024 * 1024
DEFAULT_PORT = 8765
DISCOVERY_PORT = 8766
DISCOVERY_MAGIC = b"RSTK_DISCOVER_V1"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = 1
SOCKET_TIMEOUT_SEC = 180.0
CAPTURE_ROOT = Path("pc_captures")

HDR_STRUCT = struct.Struct(">BI")
U32_STRUCT = struct.Struct(">I")
_GPU_JOB_SEM = threading.Semaphore(1)


# -----------------------------------------------------------------------------
# Socket helpers
# -----------------------------------------------------------------------------
def recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    pos = 0
    while pos < n:
        chunk = sock.recv(n - pos)
        if not chunk:
            return None
        mv[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    return bytes(buf)


def recv_packet(sock: socket.socket) -> Optional[tuple[int, bytes]]:
    hdr = recv_exact(sock, HDR_STRUCT.size)
    if hdr is None:
        return None
    msg_type, length = HDR_STRUCT.unpack(hdr)
    if length > MAX_PACKET_BYTES:
        raise ValueError(f"Packet too large: {length} bytes")
    payload = recv_exact(sock, length)
    if payload is None:
        return None
    return msg_type, payload


def send_packet(sock: socket.socket, lock: threading.Lock, msg_type: int, payload: bytes) -> None:
    hdr = HDR_STRUCT.pack(msg_type, len(payload))
    with lock:
        sock.sendall(hdr + payload)


def send_json(sock: socket.socket, lock: threading.Lock, msg_type: int, obj: dict[str, Any]) -> None:
    send_packet(sock, lock, msg_type, json.dumps(obj, separators=(",", ":")).encode("utf-8"))


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("172.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("1.1.1.1", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127.") and ip not in ips:
            ips.insert(0, ip)
    except Exception:
        pass
    return ips


# -----------------------------------------------------------------------------
# Pure geometry / CFA / calibration helpers (exact match with Android)
# -----------------------------------------------------------------------------
def rotate_cfa(cfa: int, degrees: int) -> int:
    """Matches clockwise 90-degree pixel rotation: (x, y) -> (side - 1 - y, x)."""
    steps = (((degrees % 360) + 360) % 360) // 90
    c = cfa
    for _ in range(steps):
        if c == 0:
            c = 1
        elif c == 1:
            c = 3
        elif c == 3:
            c = 2
        elif c == 2:
            c = 0
        else:
            c = -1
    return c


def normalize_ccm(ccm_list: Optional[list[float]]) -> Optional[np.ndarray]:
    if not ccm_list or len(ccm_list) != 9:
        return None
    m = np.array(ccm_list, dtype=np.float32).reshape(3, 3)
    if not np.all(np.isfinite(m)) or np.max(np.abs(m)) > 4.0:
        return None
    for r in range(3):
        s = float(np.sum(m[r]))
        if s < 0.55 or s > 1.55:
            return None
        m[r] /= s
    return m


def plan_two_stage(orig_w: int, orig_h: int, target_zoom: int, expected_frames: int) -> dict[str, Any]:
    desired_w = orig_w * target_zoom
    desired_h = orig_h * target_zoom
    cap_ratio = min(1.0, MAX_OUTPUT_DIM / max(desired_w, desired_h))
    final_w = max(2, min(MAX_OUTPUT_DIM, round(desired_w * cap_ratio)))
    final_h = max(2, min(MAX_OUTPUT_DIM, round(desired_h * cap_ratio)))
    was_capped = cap_ratio < 0.999

    max_s1 = 8 if (expected_frames >= 256 and target_zoom >= 8) else 4
    s1_scale = max(2, min(max_s1, target_zoom))
    max_s1_dim = 2048  # PC has generous VRAM; keep Stage 1 up to 2048px!
    while s1_scale > 4 and max(orig_w, orig_h) * s1_scale > max_s1_dim:
        s1_scale //= 2
    s1_w = min(final_w, orig_w * s1_scale)
    s1_h = min(final_h, orig_h * s1_scale)
    if s1_w != orig_w * s1_scale or s1_h != orig_h * s1_scale:
        r = min(final_w / max(1, orig_w * s1_scale), final_h / max(1, orig_h * s1_scale), max_s1_dim / max(1, max(orig_w, orig_h) * s1_scale))
        in_w = max(16, round(orig_w * r))
        in_h = max(16, round(orig_h * r))
        s1_w = min(final_w, in_w * s1_scale)
        s1_h = min(final_h, in_h * s1_scale)
    else:
        in_w = orig_w
        in_h = orig_h
    return {
        "stage1_in_w": in_w,
        "stage1_in_h": in_h,
        "stage1_scale": s1_scale,
        "stage1_out_w": s1_w,
        "stage1_out_h": s1_h,
        "final_w": final_w,
        "final_h": final_h,
        "was_capped": was_capped,
    }


def drizzle_sigma_for(scale: int, frame_count: int) -> float:
    s = max(0.60, 0.34 * scale)
    if frame_count >= 512 and scale >= 6:
        s *= 0.54
    elif frame_count >= 256 and scale >= 6:
        s *= 0.58
    elif frame_count >= 512 and scale >= 4:
        s *= 0.44
    elif frame_count >= 256 and scale >= 4:
        s *= 0.56
    elif frame_count >= 64 and scale >= 4:
        s *= 0.72
    elif frame_count >= 24 and scale >= 4:
        s *= 0.80
    elif frame_count <= 4:
        s *= 1.12
    return max(0.50, s)


# -----------------------------------------------------------------------------
# Frame decoding (RAW / YUV / JPEG) -> linear float32 RGB (H, W, 3) + cfa
# -----------------------------------------------------------------------------
def _bayer_channel_maps(cfa: int, h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.indices((h, w))
    ox = xx & 1
    oy = yy & 1
    if cfa == 0:  # RGGB
        r = (oy == 0) & (ox == 0)
        b = (oy == 1) & (ox == 1)
    elif cfa == 1:  # GRBG
        r = (oy == 0) & (ox == 1)
        b = (oy == 1) & (ox == 0)
    elif cfa == 2:  # GBRG
        b = (oy == 0) & (ox == 1)
        r = (oy == 1) & (ox == 0)
    else:  # BGGR
        b = (oy == 0) & (ox == 0)
        r = (oy == 1) & (ox == 1)
    g = ~(r | b)
    return r, g, b


def _suppress_hot_pixels(norm: np.ndarray, threshold: float = 0.30) -> np.ndarray:
    """Isolated-spike-only Bayer hot/dead pixel suppression requiring BOTH same-channel 3x3
    AND physically adjacent ±1 cross-channel isolation (never punches holes in LEDs, stars, or glints!)."""
    h, w = norm.shape
    if h < 6 or w < 6:
        return norm
    out = norm.copy()
    pad1 = np.pad(norm, 1, mode="edge")
    cross_max = np.maximum.reduce([pad1[:-2, 1:-1], pad1[2:, 1:-1], pad1[1:-1, :-2], pad1[1:-1, 2:]])
    cross_min = np.minimum.reduce([pad1[:-2, 1:-1], pad1[2:, 1:-1], pad1[1:-1, :-2], pad1[1:-1, 2:]])
    for oy in (0, 1):
        for ox in (0, 1):
            sub = norm[oy::2, ox::2]
            if sub.shape[0] < 3 or sub.shape[1] < 3:
                continue
            nbr_max = np.full_like(sub, -1e9)
            nbr_min = np.full_like(sub, 1e9)
            pad = np.pad(sub, 1, mode="edge")
            for dy in (0, 1, 2):
                for dx in (0, 1, 2):
                    if dy == 1 and dx == 1:
                        continue
                    nb = pad[dy : dy + sub.shape[0], dx : dx + sub.shape[1]]
                    nbr_max = np.maximum(nbr_max, nb)
                    nbr_min = np.minimum(nbr_min, nb)
            cmax = cross_max[oy::2, ox::2]
            cmin = cross_min[oy::2, ox::2]
            hot = (sub > nbr_max + threshold) & (sub > cmax + threshold)
            dead = (sub < nbr_min - threshold) & (sub < cmin - threshold)
            if np.any(hot) or np.any(dead):
                out_sub = out[oy::2, ox::2]
                out_sub[hot] = nbr_max[hot]
                out_sub[dead] = nbr_min[dead]
    return out


def decode_raw_frame(
    raw_bytes: bytes,
    w: int,
    h: int,
    cfa: int,
    black_levels: list[float],
    white_level: float,
    wb_gains: list[float],
    rotation_deg: int,
    start_x: int,
    start_y: int,
    full_w: int,
    full_h: int,
    ccm: Optional[np.ndarray],
    shading_map: Optional[np.ndarray],
    shading_cols: int,
    shading_rows: int,
    suppress_hot: bool,
    exposure_scale: float,
) -> tuple[np.ndarray, int]:
    raw_u16 = np.frombuffer(raw_bytes, dtype="<u2", count=w * h).reshape(h, w).astype(np.float32)
    bl = np.array(black_levels if len(black_levels) == 4 else [0, 0, 0, 0], dtype=np.float32)
    white = max(float(white_level), 255.0)

    # Black-level subtract per 2x2 pattern index (oy<<1 | ox)
    bl_plane = np.empty((h, w), dtype=np.float32)
    bl_plane[0::2, 0::2] = bl[0]
    bl_plane[0::2, 1::2] = bl[1]
    bl_plane[1::2, 0::2] = bl[2]
    bl_plane[1::2, 1::2] = bl[3]
    norm = np.clip((raw_u16 - bl_plane) / np.maximum(1.0, white - bl_plane), 0.0, 1.0)

    # Bilinear lens shading map correction over exact ROI sensor region
    if shading_map is not None and shading_cols >= 2 and shading_rows >= 2 and full_w > 0 and full_h > 0:
        grid = shading_map.reshape(shading_rows, shading_cols, 4)
        xs = np.linspace(start_x / max(1, full_w), min(1.0, (start_x + w - 1) / max(1, full_w)), w, dtype=np.float32) * (shading_cols - 1)
        ys = np.linspace(start_y / max(1, full_h), min(1.0, (start_y + h - 1) / max(1, full_h)), h, dtype=np.float32) * (shading_rows - 1)
        map_x, map_y = np.meshgrid(xs, ys)
        for oy in (0, 1):
            for ox in (0, 1):
                ch = (oy << 1) | ox
                gain_ch = cv2.remap(
                    grid[:, :, ch].astype(np.float32),
                    map_x[oy::2, ox::2],
                    map_y[oy::2, ox::2],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                norm[oy::2, ox::2] *= np.clip(gain_ch, 0.5, 4.0)

    # White balance gains normalized to G_even
    g_norm = max(float(wb_gains[1]), 0.01) if len(wb_gains) >= 4 else 1.0
    r_gain = float(np.clip(wb_gains[0] / g_norm, 0.4, 4.0)) if len(wb_gains) >= 4 else 1.0
    g_odd_gain = float(np.clip(wb_gains[2] / g_norm, 0.8, 1.25)) if len(wb_gains) >= 4 else 1.0
    b_gain = float(np.clip(wb_gains[3] / g_norm, 0.4, 4.0)) if len(wb_gains) >= 4 else 1.0

    r_mask, g_mask, b_mask = _bayer_channel_maps(cfa, h, w)
    norm[r_mask] *= r_gain
    norm[b_mask] *= b_gain
    norm[1::2, :][g_mask[1::2, :]] *= g_odd_gain
    norm = np.clip(norm, 0.0, 1.0)

    if suppress_hot:
        norm = _suppress_hot_pixels(norm)

    # Explicit exact bilinear demosaic (avoids OpenCV Bayer R/B naming mismatch vs Camera2)
    rgb = _demosaic_bilinear_exact(norm, r_mask, g_mask, b_mask, cfa)

    # Neutralize sensor-clipped white highlights (kills magenta cast without muting colored LEDs)
    rv, gv, bv = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    white_clip = (gv >= 0.94) & (rv >= 0.88) & (bv >= 0.88)
    if np.any(white_clip):
        peak = np.minimum(1.0, np.maximum(rv, np.maximum(gv, bv)))
        t = np.clip((gv - 0.94) / 0.06, 0.0, 1.0)
        for c in range(3):
            rgb[:, :, c] = np.where(white_clip, rgb[:, :, c] + (peak - rgb[:, :, c]) * t, rgb[:, :, c])

    if ccm is not None:
        rgb = np.maximum(0.0, rgb @ ccm.T)

    rot_steps = (((rotation_deg % 360) + 360) % 360) // 90
    if rot_steps:
        # Match Android clockwise rotation: np.rot90(k=-rot_steps) rotates clockwise!
        rgb = np.ascontiguousarray(np.rot90(rgb, k=-rot_steps))

    if exposure_scale != 1.0:
        rgb *= float(exposure_scale)
    return rgb.astype(np.float32), rotate_cfa(cfa, rotation_deg)


def _demosaic_bilinear_exact(
    norm: np.ndarray, r_mask: np.ndarray, g_mask: np.ndarray, b_mask: np.ndarray, cfa: int
) -> np.ndarray:
    h, w = norm.shape
    rb_k = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=np.float32)
    g_k = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)

    r_img = cv2.filter2D(norm * r_mask, cv2.CV_32F, rb_k, borderType=cv2.BORDER_REFLECT_101)
    g_img = cv2.filter2D(norm * g_mask, cv2.CV_32F, g_k, borderType=cv2.BORDER_REFLECT_101)
    b_img = cv2.filter2D(norm * b_mask, cv2.CV_32F, rb_k, borderType=cv2.BORDER_REFLECT_101)

    r_img[r_mask] = norm[r_mask]
    g_img[g_mask] = norm[g_mask]
    b_img[b_mask] = norm[b_mask]
    return np.stack([r_img, g_img, b_img], axis=-1)


def srgb_to_linear_np(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, np.power(np.clip((x + 0.055) / 1.055, 0.0, 1.0), 2.4)).astype(np.float32)


def decode_yuv_frame(yuv_bytes: bytes, w: int, h: int, rotation_deg: int, exposure_scale: float) -> tuple[np.ndarray, int]:
    y_sz = w * h
    uv_sz = (w // 2) * (h // 2)
    y = np.frombuffer(yuv_bytes, dtype=np.uint8, count=y_sz, offset=0).reshape(h, w).astype(np.float32)
    u = np.frombuffer(yuv_bytes, dtype=np.uint8, count=uv_sz, offset=y_sz).reshape(h // 2, w // 2).astype(np.float32) - 128.0
    v = np.frombuffer(yuv_bytes, dtype=np.uint8, count=uv_sz, offset=y_sz + uv_sz).reshape(h // 2, w // 2).astype(np.float32) - 128.0
    u_full = cv2.resize(u, (w, h), interpolation=cv2.INTER_NEAREST)
    v_full = cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)
    rs = np.clip((y + 1.402 * v_full) / 255.0, 0.0, 1.0)
    gs = np.clip((y - 0.344136 * u_full - 0.714136 * v_full) / 255.0, 0.0, 1.0)
    bs = np.clip((y + 1.772 * u_full) / 255.0, 0.0, 1.0)
    rgb = srgb_to_linear_np(np.stack([rs, gs, bs], axis=-1))
    rot_steps = (((rotation_deg % 360) + 360) % 360) // 90
    if rot_steps:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=-rot_steps))
    if exposure_scale != 1.0:
        rgb *= float(exposure_scale)
    return rgb, -1


def decode_jpeg_frame(jpg_bytes: bytes, exposure_scale: float) -> tuple[np.ndarray, int]:
    bgr = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid JPEG frame bytes")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lin = srgb_to_linear_np(rgb)
    if exposure_scale != 1.0:
        lin *= float(exposure_scale)
    return lin, -1


# -----------------------------------------------------------------------------
# GPU-Accelerated Tone Mapping & Auto Stretch (exact match with ToneMapper.kt)
# -----------------------------------------------------------------------------
def auto_stretch_params(rgb_lin: np.ndarray) -> dict[str, float]:
    lum = 0.2126 * rgb_lin[:, :, 0] + 0.7152 * rgb_lin[:, :, 1] + 0.0722 * rgb_lin[:, :, 2]
    flat = np.maximum(0.0, lum[np.isfinite(lum)])
    if flat.size < 8:
        return {"exposureEv": 0.0, "shadowsLift": 0.0, "highlightsRecovery": 0.30, "contrast": 0.0, "blackPoint": 0.0}
    step = max(1, flat.size // 65536)
    samples = np.sort(flat[::step])
    p1 = float(samples[int(len(samples) * 0.01)])
    p50 = float(samples[int(len(samples) * 0.50)])
    p995 = float(samples[min(len(samples) - 1, int(len(samples) * 0.995))])
    bp = float(np.clip(p1 * 0.92, 0.0, 0.20))
    span = max(p995 - bp, 1e-3)
    # Map 99.5th percentile near 0.96 linear (not 1.45!) so daylight shots stay rich & natural
    # instead of washing out +1 to +2 EV bright cream.
    ev = float(np.clip(math.log2(0.96 / span), -3.0, 4.0))
    med_after = max(0.0, p50 - bp) * (2.0 ** ev)
    lift = float(np.clip((0.12 - med_after) / 0.12 * 0.38, 0.0, 0.38)) if med_after < 0.12 else 0.0
    return {
        "exposureEv": ev,
        "shadowsLift": lift,
        "highlightsRecovery": 0.45,
        "contrast": 0.18,
        "blackPoint": bp,
    }


def tone_map_rgb_np(rgb_lin: np.ndarray, settings: dict[str, float]) -> np.ndarray:
    """Returns float32 sRGB [0, 1] matching RayleighStack ToneMapper + filmic highlight desaturation."""
    ev_gain = float(2.0 ** np.clip(settings["exposureEv"], -3.0, 4.0))
    bp = float(np.clip(settings["blackPoint"], 0.0, 0.25))
    # Subtract blackPoint in PRE-EV linear space (exact match with auto_stretch_params!)
    # so boosting EV never leaves a lifted milky gray/pink haze!
    bp_scaled = bp * ev_gain if bp > 0.0 else 0.0
    inv_bp_span = 1.0 / max(0.1, 1.0 - min(bp, 0.5)) if bp > 0.0 else 1.0
    lift = float(np.clip(settings["shadowsLift"], 0.0, 1.0))
    hr = float(np.clip(settings["highlightsRecovery"], 0.0, 1.0))
    contrast = float(np.clip(settings["contrast"], -0.5, 1.0))

    rgb = np.maximum(0.0, np.nan_to_num(rgb_lin, nan=0.0, posinf=1.0, neginf=0.0)).astype(np.float32)
    l0 = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    safe_l0 = np.maximum(l0, 1e-6)
    l = l0 * ev_gain
    if bp_scaled > 0.0:
        l = np.maximum(0.0, (l - bp_scaled) * inv_bp_span)
    if lift > 0.0:
        l = l * (1.0 + (lift * 2.4) / (1.0 + 7.5 * l))
    knee, headroom = 0.35, 0.65
    if hr > 0.0:
        soft = np.where(l <= knee, l, knee + headroom * ((l - knee) / np.maximum(1e-6, (l - knee) + headroom)))
        l = l + hr * (soft - l)

    scale = np.where(l0 > 1e-6, l / safe_l0, 0.0)
    c_lin = rgb * scale[:, :, None]

    if hr > 0.0:
        max_ch = np.max(c_lin, axis=2)
        over = max_ch > 1.0
        if np.any(over):
            ex = max_ch - knee
            cm = knee + headroom * (ex / (ex + headroom))
            tm = max_ch + hr * (cm - max_ch)
            cs = np.where(over, tm / np.maximum(max_ch, 1e-6), 1.0)
            c_lin *= cs[:, :, None]
        l_pre = l0 * ev_gain
        desat = np.clip((l_pre - 0.95) / 1.5, 0.0, 1.0) * hr
        if np.any(desat > 0):
            c_lin = c_lin + (l[:, :, None] - c_lin) * desat[:, :, None]

    c_lin = np.clip(c_lin, 0.0, 1.0)
    srgb = np.where(c_lin <= 0.0031308, 12.92 * c_lin, 1.055 * np.power(np.maximum(c_lin, 1e-8), 1.0 / 2.4) - 0.055)
    srgb = np.clip(srgb, 0.0, 1.0)
    if abs(contrast) > 0.005:
        sc = srgb * srgb * (3.0 - 2.0 * srgb)
        srgb = np.clip(srgb + (sc - srgb) * contrast, 0.0, 1.0)
    return srgb.astype(np.float32)


def encode_png_bytes(rgb_srgb_01: np.ndarray, bits: int = 8) -> bytes:
    bgr = rgb_srgb_01[:, :, ::-1]
    if bits == 16:
        arr = np.clip(bgr * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    else:
        arr = np.clip(bgr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return buf.tobytes()


# -----------------------------------------------------------------------------
# GPU Super-Resolution Engine (PyTorch ROCm / CUDA, clean CPU fallback)
# -----------------------------------------------------------------------------
def _binomial_smooth_gpu(x: torch.Tensor, passes: int = 1) -> torch.Tensor:
    # x: (N, 1, H, W)
    k1 = torch.tensor([0.25, 0.5, 0.25], device=x.device, dtype=x.dtype)
    kh = k1.view(1, 1, 1, 3)
    kv = k1.view(1, 1, 3, 1)
    out = x
    for _ in range(passes):
        out = F.pad(out, (1, 1, 0, 0), mode="replicate")
        out = F.conv2d(out, kh)
        out = F.pad(out, (0, 0, 1, 1), mode="replicate")
        out = F.conv2d(out, kv)
    return out


def _sharpness_scores_gpu(grays: torch.Tensor) -> torch.Tensor:
    # grays: (N, H, W)
    x = _binomial_smooth_gpu(grays.unsqueeze(1), passes=1)
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    lap = F.conv2d(x, lap_k)
    lap_var = lap.flatten(1).var(dim=1, unbiased=False)
    int_var = x.flatten(1).var(dim=1, unbiased=False)
    return lap_var / (int_var + 1e-6)


def _phase_correlate_shift_gpu(
    ref_fft_conj: torch.Tensor,
    hann: torch.Tensor,
    tgt: torch.Tensor,
    max_shift_px: float,
    fft_h: int,
    fft_w: int,
) -> tuple[float, float, float, float]:
    """Returns (dx, dy, peak, psr) where target(x,y) ~ ref(x - dx, y - dy)."""
    h, w = tgt.shape
    t0 = (tgt - tgt.mean()) * hann
    padded = torch.zeros((fft_h, fft_w), device=tgt.device, dtype=tgt.dtype)
    padded[:h, :w] = t0
    tf = torch.fft.rfft2(padded)
    cross = ref_fft_conj * tf
    mag = cross.abs()
    eps = torch.clamp(mag.mean() * 1e-3, min=1e-12)
    pc = torch.fft.irfft2(cross / (mag + eps), s=(fft_h, fft_w))
    pc = torch.fft.fftshift(pc)

    cy, cx = fft_h // 2, fft_w // 2
    flat_idx = int(torch.argmax(pc).item())
    py, px = divmod(flat_idx, fft_w)
    peak = float(pc[py, px].item())

    # Parabolic sub-pixel interpolation
    sub_x = 0.0
    sub_y = 0.0
    if 0 < px < fft_w - 1:
        l, c, r = float(pc[py, px - 1]), peak, float(pc[py, px + 1])
        d = l - 2.0 * c + r
        if abs(d) > 1e-12:
            sub_x = max(-0.6, min(0.6, (l - r) / (2.0 * d)))
    if 0 < py < fft_h - 1:
        u, c, dn = float(pc[py - 1, px]), peak, float(pc[py + 1, px])
        d = u - 2.0 * c + dn
        if abs(d) > 1e-12:
            sub_y = max(-0.6, min(0.6, (u - dn) / (2.0 * d)))

    # Mask peak neighborhood (5px radius) to compute PSR
    y0, y1 = max(0, py - 5), min(fft_h, py + 6)
    x0, x1 = max(0, px - 5), min(fft_w, px + 6)
    mask_vals = pc.clone()
    mask_vals[y0:y1, x0:x1] = float("nan")
    valid = mask_vals[~torch.isnan(mask_vals)]
    side_mean = float(valid.mean().item())
    side_std = float(valid.std().item()) + 1e-12
    psr = (peak - side_mean) / side_std

    # ref_fft_conj * tf -> peak at +(tgt_shift - ref_shift)
    dx = (px + sub_x) - cx
    dy = (py + sub_y) - cy
    if math.hypot(dx, dy) > max_shift_px:
        return dx, dy, peak, psr
    return dx, dy, peak, psr


def _warp_grid_shift_gpu(img_chw: torch.Tensor, dx: float, dy: float, angle_deg: float) -> torch.Tensor:
    """Samples target at (x + dx, y + dy) with small rotation angle_deg around center -> aligned to ref."""
    c, h, w = img_chw.shape
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    # Normalized grid_sample coordinates in [-1, 1] with align_corners=True
    sx = 2.0 / max(1, w - 1)
    sy = 2.0 / max(1, h - 1)
    theta = torch.tensor(
        [
            [ca, -sa * (h - 1) / max(1, w - 1), dx * sx],
            [sa * (w - 1) / max(1, h - 1), ca, dy * sy],
        ],
        device=img_chw.device,
        dtype=img_chw.dtype,
    ).unsqueeze(0)
    grid = F.affine_grid(theta, (1, c, h, w), align_corners=True)
    return F.grid_sample(img_chw.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)


def _ncc_gpu(a: torch.Tensor, b: torch.Tensor) -> float:
    am = a - a.mean()
    bm = b - b.mean()
    denom = torch.sqrt((am * am).sum() * (bm * bm).sum()).item() + 1e-12
    return float((am * bm).sum().item() / denom)


def _refine_rotation_gpu(ref_s: torch.Tensor, tgt_s: torch.Tensor, dx: float, dy: float, max_deg: float = 2.5) -> tuple[float, float, float, float]:
    # Coarse search on 11 angles, then fine ±0.4° search around best.
    best_ncc = _ncc_gpu(ref_s, _warp_grid_shift_gpu(tgt_s.unsqueeze(0), dx, dy, 0.0).squeeze(0))
    best_ang = 0.0
    for ang in np.linspace(-max_deg, max_deg, 11):
        w_t = _warp_grid_shift_gpu(tgt_s.unsqueeze(0), dx, dy, float(ang)).squeeze(0)
        sc = _ncc_gpu(ref_s, w_t)
        if sc > best_ncc:
            best_ncc = sc
            best_ang = float(ang)
    for off in (-0.30, -0.15, 0.15, 0.30):
        ang = best_ang + off
        w_t = _warp_grid_shift_gpu(tgt_s.unsqueeze(0), dx, dy, ang).squeeze(0)
        sc = _ncc_gpu(ref_s, w_t)
        if sc > best_ncc:
            best_ncc = sc
            best_ang = ang
    return dx, dy, best_ang, best_ncc


def _estimate_psf_sigma(stage1_np: np.ndarray, scale: int, is_precision: bool) -> float:
    lum = 0.2126 * stage1_np[:, :, 0] + 0.7152 * stage1_np[:, :, 1] + 0.0722 * stage1_np[:, :, 2]
    h, w = lum.shape
    fallback = float(np.clip(0.55 + 0.48 * scale, 1.0, 4.4)) if is_precision else float(np.clip(0.55 + 0.25 * scale, 0.85, 2.2))
    if h < 32 or w < 32:
        return fallback
    peak_lum = max(0.05, float(np.percentile(lum[:: max(1, h // 64), :: max(1, w // 64)], 99.5)))
    grad_thr = max(0.015, peak_lum * 0.08)
    step_thr = max(0.04, peak_lum * 0.22)
    max_span = max(12, scale * 4)
    widths: list[float] = []
    for y in range(4, h - 4, max(2, h // 96)):
        row = lum[y]
        x = 4
        while x < w - 4 and len(widths) < 2048:
            diff = float(row[x + 1] - row[x - 1])
            if abs(diff) > grad_thr:
                d = 1.0 if diff > 0 else -1.0
                lo = hi = float(row[x])
                lx = rx = x
                k = 1
                while k <= max_span and x - k >= 0:
                    v = float(row[x - k])
                    if d * (lo - v) >= -0.001:
                        if d * (lo - v) > 0:
                            lo, lx = v, x - k
                        k += 1
                    else:
                        break
                k = 1
                while k <= max_span and x + k < w:
                    v = float(row[x + k])
                    if d * (v - hi) >= -0.001:
                        if d * (v - hi) > 0:
                            hi, rx = v, x + k
                        k += 1
                    else:
                        break
                step_h = abs(hi - lo)
                if step_h > step_thr and 2 <= rx - lx <= max_span * 2:
                    v10 = lo + d * step_h * 0.10
                    v90 = lo + d * step_h * 0.90
                    x10, x90 = float(lx), float(rx)
                    for sx in range(lx, rx):
                        a, c = float(row[sx]), float(row[sx + 1])
                        if d * (c - v10) >= 0 and d * (a - v10) <= 0:
                            x10 = sx + float(np.clip((v10 - a) / (c - a + 1e-6 * d), 0.0, 1.0))
                            break
                    for sx in range(rx, lx, -1):
                        a, c = float(row[sx - 1]), float(row[sx])
                        if d * (c - v90) >= 0 and d * (a - v90) <= 0:
                            x90 = (sx - 1) + float(np.clip((v90 - a) / (c - a + 1e-6 * d), 0.0, 1.0))
                            break
                    w1090 = x90 - x10
                    if 0.8 <= w1090 <= max_span * 1.8:
                        widths.append(w1090)
                    x += max_span
            x += max(2, w // 96)
    if len(widths) < 16:
        return fallback
    widths.sort()
    p35 = widths[int(len(widths) * 0.35)]
    factor = 0.84 if is_precision else 0.68
    est = (p35 / 2.563) * factor
    max_sig = min(4.6, 1.4 + 0.45 * scale) if is_precision else min(2.8, 1.1 + 0.32 * scale)
    return float(np.clip(est, 0.85, max_sig))


def _lateral_ca_correct_gpu(img_hwc: torch.Tensor) -> tuple[torch.Tensor, bool, dict[str, float]]:
    """Native 1:1 gradient correlation on centered <=320px crop aligning R & B onto G."""
    h, w, _ = img_hwc.shape
    if h < 32 or w < 32:
        return img_hwc, False, {"rDx": 0.0, "rDy": 0.0, "bDx": 0.0, "bDy": 0.0}
    cw, ch = min(w, 320), min(h, 320)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    crop = img_hwc[y0 : y0 + ch, x0 : x0 + cw]

    def grad_mag(plane: torch.Tensor) -> torch.Tensor:
        gx = plane[1:-1, 2:] - plane[1:-1, :-2]
        gy = plane[2:, 1:-1] - plane[:-2, 1:-1]
        return torch.sqrt(gx * gx + gy * gy + 1e-12)

    gg = grad_mag(crop[:, :, 1])
    if float(gg.max().item()) < 0.03:
        return img_hwc, False, {"rDx": 0.0, "rDy": 0.0, "bDx": 0.0, "bDy": 0.0}

    def est_shift(plane: torch.Tensor) -> tuple[float, float]:
        cg = grad_mag(plane)
        rad = 2
        dim = 5
        scores = np.zeros((dim, dim), dtype=np.float64)
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                scores[dy + rad, dx + rad] = float(
                    (gg[2:-2, 2:-2] * cg[2 + dy : cg.shape[0] - 2 + dy, 2 + dx : cg.shape[1] - 2 + dx]).sum().item()
                )
        bj, bi = np.unravel_index(int(np.argmax(scores)), scores.shape)
        best = scores[bj, bi]
        if best <= max(1e-12, scores[rad, rad]) * 1.005:
            return 0.0, 0.0
        sub_x = sub_y = 0.0
        if 0 < bi < dim - 1:
            l, c, r = scores[bj, bi - 1], best, scores[bj, bi + 1]
            d = l - 2.0 * c + r
            if abs(d) > 1e-12:
                sub_x = max(-0.6, min(0.6, (l - r) / (2.0 * d)))
        if 0 < bj < dim - 1:
            u, c, dn = scores[bj - 1, bi], best, scores[bj + 1, bi]
            d = u - 2.0 * c + dn
            if abs(d) > 1e-12:
                sub_y = max(-0.6, min(0.6, (u - dn) / (2.0 * d)))
        return float(np.clip(bi - rad + sub_x, -1.5, 1.5)), float(np.clip(bj - rad + sub_y, -1.5, 1.5))

    rdx, rdy = est_shift(crop[:, :, 0])
    bdx, bdy = est_shift(crop[:, :, 2])
    out = img_hwc.clone()
    applied = False
    if math.hypot(rdx, rdy) >= 0.22:
        out[:, :, 0] = _warp_grid_shift_gpu(img_hwc[:, :, 0].unsqueeze(0), rdx, rdy, 0.0).squeeze(0)
        applied = True
    if math.hypot(bdx, bdy) >= 0.22:
        out[:, :, 2] = _warp_grid_shift_gpu(img_hwc[:, :, 2].unsqueeze(0), bdx, bdy, 0.0).squeeze(0)
        applied = True
    return out, applied, {"rDx": rdx, "rDy": rdy, "bDx": bdx, "bDy": bdy}


def _richardson_lucy_gpu(img_hwc: torch.Tensor, iterations: int, sigma: float, tv_lambda: float) -> torch.Tensor:
    if iterations <= 0 or sigma <= 0.1:
        return img_hwc
    rad = max(1, min(14, math.ceil(2.4 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=img_hwc.device, dtype=torch.float32)
    k1 = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k1 = k1 / k1.sum()
    kh = k1.view(1, 1, 1, -1)
    kv = k1.view(1, 1, -1, 1)

    def blur(x: torch.Tensor) -> torch.Tensor:
        y = F.pad(x, (rad, rad, 0, 0), mode="replicate")
        y = F.conv2d(y, kh)
        y = F.pad(y, (0, 0, rad, rad), mode="replicate")
        return F.conv2d(y, kv)

    r, g, b = img_hwc[:, :, 0], img_hwc[:, :, 1], img_hwc[:, :, 2]
    obs = torch.clamp(0.2126 * r + 0.7152 * g + 0.0722 * b, min=0.0)
    # Use actual image peak (not forced >= 1.0) so TV regularization scales accurately on dim linear RAW!
    peak = max(0.05, float(obs.max().item()))
    est = obs.clone().unsqueeze(0).unsqueeze(0)
    obs_4d = obs.unsqueeze(0).unsqueeze(0)
    max_est = peak * 1.15
    tv_eps2 = max(0.008, peak * 0.04) ** 2

    for _ in range(iterations):
        blurred = torch.clamp(blur(est), min=1e-4)
        ratio = torch.clamp(obs_4d / blurred, 0.30, 3.2)
        corr = blur(ratio)
        if tv_lambda > 1e-4:
            c4 = est
            xp = F.pad(c4[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
            xm = F.pad(c4[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
            yp = F.pad(c4[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
            ym = F.pad(c4[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
            dx1, dy1 = xp - c4, yp - c4
            dx0, dy0 = c4 - xm, c4 - ym
            g1 = torch.sqrt(dx1 * dx1 + dy1 * dy1 + tv_eps2)
            g0 = torch.sqrt(dx0 * dx0 + dy0 * dy0 + tv_eps2)
            div = torch.clamp((dx1 / g1 - dx0 / g0) + (dy1 / g1 - dy0 / g0), -2.0, 2.0)
            tv_factor = torch.clamp(1.0 / (1.0 - tv_lambda * div), 0.92, 1.08)
            est = torch.clamp(est * corr * tv_factor, 0.0, max_est)
        else:
            est = torch.clamp(est * corr, 0.0, max_est)

    est_2d = est[0, 0]
    sky_start = max(0.002, peak * 0.008)
    sky_span = max(0.015, peak * 0.04)
    fade = torch.clamp((obs - sky_start) / sky_span, 0.0, 1.0)
    blended = obs + (est_2d - obs) * fade
    gain = torch.clamp(blended / torch.clamp(obs, min=1e-4), 0.4, 2.0)
    return torch.clamp(img_hwc * gain.unsqueeze(2), min=0.0)


def _unsharp_mask_gpu(img_hwc: torch.Tensor, amount: float, sigma: float, threshold: float = 0.008) -> torch.Tensor:
    if amount <= 0.01 or sigma <= 0.1:
        return img_hwc
    rad = max(1, min(6, math.ceil(2.5 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=img_hwc.device, dtype=torch.float32)
    k1 = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k1 = k1 / k1.sum()
    lum = 0.2126 * img_hwc[:, :, 0] + 0.7152 * img_hwc[:, :, 1] + 0.0722 * img_hwc[:, :, 2]
    x = lum.unsqueeze(0).unsqueeze(0)
    y = F.pad(x, (rad, rad, 0, 0), mode="replicate")
    y = F.conv2d(y, k1.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, rad, rad), mode="replicate")
    blurred = F.conv2d(y, k1.view(1, 1, -1, 1))[0, 0]
    detail = lum - blurred
    abs_d = detail.abs()
    cored = torch.where(abs_d > threshold, torch.sign(detail) * (abs_d - threshold), torch.zeros_like(detail))
    t = abs_d / 0.14
    edge_gain = 1.0 / (1.0 + t * t)
    delta = (amount * cored * edge_gain).unsqueeze(2)
    return torch.clamp(img_hwc + delta, min=0.0)


def _lanczos3_resample_np(img_hwc: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Progressive 2x Lanczos-4/3 upscale via OpenCV SIMD on CPU (~25ms for 4096x4096 on 9950X3D!)."""
    cur = img_hwc
    while cur.shape[1] * 2 < int(out_w * 0.72) and cur.shape[0] * 2 < int(out_h * 0.72):
        cur = np.maximum(0.0, cv2.resize(cur, (cur.shape[1] * 2, cur.shape[0] * 2), interpolation=cv2.INTER_LANCZOS4))
    if cur.shape[1] != out_w or cur.shape[0] != out_h:
        cur = np.maximum(0.0, cv2.resize(cur, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4))
    return cur.astype(np.float32)


def _bayer_weights_tensor(cfa: int, h: int, w: int, interp_w: float, device: torch.device) -> torch.Tensor:
    """Returns (H, W, 3) per-pixel Bayer Drizzle site weights on GPU."""
    r_m, g_m, b_m = _bayer_channel_maps(cfa, h, w)
    w_arr = np.full((h, w, 3), interp_w, dtype=np.float32)
    w_arr[:, :, 0][r_m] = 1.0
    w_arr[:, :, 1][g_m] = 1.0
    w_arr[:, :, 2][b_m] = 1.0
    return torch.from_numpy(w_arr).to(device)


def _suppress_hot_pixels_gpu(y_t: torch.Tensor, threshold: float = 0.30) -> torch.Tensor:
    """
    Isolated-spike-only GPU hot/dead pixel suppression on (N, H, W) Bayer tensor.
    Requires BOTH same-channel ±2 8-neighbor isolation AND physically adjacent ±1 cross-channel
    isolation — real defective silicon pixels trigger both, while lens-blurred LEDs, stars,
    IR spots, and specular glints ALWAYS light their ±1 neighbors via the Airy disc!
    """
    n, h, w = y_t.shape
    if h < 6 or w < 6:
        return y_t
    out = y_t.clone()
    for s0 in range(0, n, 128):
        blk = y_t[s0 : s0 + 128]
        pad1 = F.pad(blk.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
        cross_max = torch.maximum(
            torch.maximum(pad1[:, :-2, 1:-1], pad1[:, 2:, 1:-1]),
            torch.maximum(pad1[:, 1:-1, :-2], pad1[:, 1:-1, 2:]),
        )
        cross_min = torch.minimum(
            torch.minimum(pad1[:, :-2, 1:-1], pad1[:, 2:, 1:-1]),
            torch.minimum(pad1[:, 1:-1, :-2], pad1[:, 1:-1, 2:]),
        )
        for oy in (0, 1):
            for ox in (0, 1):
                chunk = blk[:, oy::2, ox::2]
                sh, sw = chunk.shape[1], chunk.shape[2]
                if sh < 3 or sw < 3:
                    continue
                pad = F.pad(chunk.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
                nbr_max = torch.full_like(chunk, -1e9)
                nbr_min = torch.full_like(chunk, 1e9)
                for dy in (0, 1, 2):
                    for dx in (0, 1, 2):
                        if dy == 1 and dx == 1:
                            continue
                        nb = pad[:, dy : dy + sh, dx : dx + sw]
                        nbr_max = torch.maximum(nbr_max, nb)
                        nbr_min = torch.minimum(nbr_min, nb)
                cmax = cross_max[:, oy::2, ox::2]
                cmin = cross_min[:, oy::2, ox::2]
                hot = (chunk > nbr_max + threshold) & (chunk > cmax + threshold)
                dead = (chunk < nbr_min - threshold) & (chunk < cmin - threshold)
                if bool(hot.any().item()) or bool(dead.any().item()):
                    out_sub = out[s0 : s0 + 128, oy::2, ox::2]
                    out_sub[hot] = nbr_max[hot]
                    out_sub[dead] = nbr_min[dead]
    return out


def _prepare_bayer_stack_gpu(
    raw_frames: list[bytes],
    fmetas: list[dict[str, Any]],
    w: int,
    h: int,
    cfa: int,
    black_levels: list[float],
    white_level: float,
    rotation_deg: int,
    full_w: int,
    full_h: int,
    shading_map: Optional[np.ndarray],
    shading_cols: int,
    shading_rows: int,
    device: torch.device,
    suppress_hot: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Loads raw uint16 Bayer frames directly to sensor-linear float32 (N, H_rot, W_rot)
    with black-level subtraction, exact per-ROI lens shading, per-frame WB normalized to G_even,
    pre-WB raw peak tracking (for HDR saturation weighting), optional hot-pixel suppression,
    and clockwise rotation with identically rotated Bayer masks (zero pre-reconstruction demosaic/CCM!).
    """
    n = len(raw_frames)
    bl = np.array(black_levels if len(black_levels) == 4 else [0, 0, 0, 0], dtype=np.float32)
    white = max(float(white_level), 255.0)
    bl_plane = np.empty((h, w), dtype=np.float32)
    bl_plane[0::2, 0::2] = bl[0]
    bl_plane[0::2, 1::2] = bl[1]
    bl_plane[1::2, 0::2] = bl[2]
    bl_plane[1::2, 1::2] = bl[3]
    inv_span = 1.0 / np.maximum(1.0, white - bl_plane)

    r0, g0, b0 = _bayer_channel_maps(cfa, h, w)
    g_odd_mask = np.zeros((h, w), dtype=bool)
    g_odd_mask[1::2, :] = g0[1::2, :]

    # Cache shading gain map keyed by (startX, startY) so static/stand bursts compute it once
    shading_cache: dict[tuple[int, int], np.ndarray] = {}
    grid_s = (
        shading_map.reshape(shading_rows, shading_cols, 4).astype(np.float32)
        if (shading_map is not None and shading_cols >= 2 and shading_rows >= 2 and full_w > 0 and full_h > 0)
        else None
    )

    def get_shading(sx: int, sy: int) -> Optional[np.ndarray]:
        if grid_s is None:
            return None
        key = (sx, sy)
        if key not in shading_cache:
            xs = np.linspace(sx / max(1, full_w), min(1.0, (sx + w - 1) / max(1, full_w)), w, dtype=np.float32) * (shading_cols - 1)
            ys = np.linspace(sy / max(1, full_h), min(1.0, (sy + h - 1) / max(1, full_h)), h, dtype=np.float32) * (shading_rows - 1)
            mx, my = np.meshgrid(xs, ys)
            gp = np.ones((h, w), dtype=np.float32)
            for oy_ in (0, 1):
                for ox_ in (0, 1):
                    gp[oy_::2, ox_::2] = np.clip(
                        cv2.remap(
                            grid_s[:, :, (oy_ << 1) | ox_],
                            mx[oy_::2, ox_::2],
                            my[oy_::2, ox_::2],
                            interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        ),
                        0.5,
                        4.0,
                    )
            shading_cache[key] = gp
        return shading_cache[key]

    y_np = np.empty((n, h, w), dtype=np.float32)
    raw_pre_wb = np.empty((n, h, w), dtype=np.float32)
    wb_cache: dict[tuple[float, float, float, float], np.ndarray] = {}

    for i in range(n):
        arr = np.frombuffer(raw_frames[i], dtype="<u2", count=w * h).reshape(h, w).astype(np.float32)
        norm = np.clip((arr - bl_plane) * inv_span, 0.0, 1.0)
        raw_pre_wb[i] = norm
        fm = fmetas[i]
        sx = int(fm.get("startX", (full_w - w) // 2))
        sy = int(fm.get("startY", (full_h - h) // 2))
        gp = get_shading(sx, sy)
        if gp is not None:
            norm = norm * gp

        wb = fm.get("wbGains", [1.8, 1.0, 1.0, 1.5])
        wb_key = (round(float(wb[0]), 4), round(float(wb[1]), 4), round(float(wb[2]), 4), round(float(wb[3]), 4)) if len(wb) >= 4 else (1.0, 1.0, 1.0, 1.0)
        if wb_key not in wb_cache:
            g_norm = max(wb_key[1], 0.01)
            wp = np.ones((h, w), dtype=np.float32)
            wp[r0] = float(np.clip(wb_key[0] / g_norm, 0.4, 4.0))
            wp[b0] = float(np.clip(wb_key[3] / g_norm, 0.4, 4.0))
            wp[g_odd_mask] = float(np.clip(wb_key[2] / g_norm, 0.8, 1.25))
            wb_cache[wb_key] = wp
        y_np[i] = np.clip(norm * wb_cache[wb_key], 0.0, 1.0)

    rot_steps = (((rotation_deg % 360) + 360) % 360) // 90
    if rot_steps:
        y_np = np.ascontiguousarray(np.rot90(y_np, k=-rot_steps, axes=(1, 2)))
        raw_pre_wb = np.ascontiguousarray(np.rot90(raw_pre_wb, k=-rot_steps, axes=(1, 2)))
        r_m = np.ascontiguousarray(np.rot90(r0, k=-rot_steps))
        g_m = np.ascontiguousarray(np.rot90(g0, k=-rot_steps))
        b_m = np.ascontiguousarray(np.rot90(b0, k=-rot_steps))
    else:
        r_m, g_m, b_m = r0, g0, b0

    # Keep raw tensors on GPU when comfortably under 2 GB; otherwise stay on CPU pinned RAM
    est_bytes = y_np.nbytes * 2
    store_dev = device if (device.type == "cuda" and est_bytes <= 1_800_000_000) else torch.device("cpu")
    y_t = torch.from_numpy(y_np).to(store_dev)
    pre_t = torch.from_numpy(raw_pre_wb).to(store_dev)
    if suppress_hot:
        y_t = _suppress_hot_pixels_gpu(y_t, threshold=0.35)

    return y_t, pre_t, r_m, g_m, b_m, rotate_cfa(cfa, rotation_deg)


def _batched_fft_phase_corr_gpu(
    ref_g: torch.Tensor,
    imgs_g: torch.Tensor,
    hann: torch.Tensor,
    fft_h: int,
    fft_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched GPU FFT phase correlation.
    Returns (dx_fwd, dy_fwd, peak, psr) where img(x, y) ~ ref(x + dx_fwd, y + dy_fwd).
    """
    n, h, w = imgs_g.shape
    dev = imgs_g.device
    rp = torch.zeros((fft_h, fft_w), device=dev, dtype=torch.float32)
    rp[:h, :w] = (ref_g - ref_g.mean()) * hann
    rfc = torch.conj(torch.fft.rfft2(rp))

    dx_out = torch.empty(n, device=dev, dtype=torch.float32)
    dy_out = torch.empty(n, device=dev, dtype=torch.float32)
    peak_out = torch.empty(n, device=dev, dtype=torch.float32)
    psr_out = torch.empty(n, device=dev, dtype=torch.float32)

    cx, cy = fft_w // 2, fft_h // 2
    chunk = 256
    for s0 in range(0, n, chunk):
        sub = imgs_g[s0 : s0 + chunk]
        bs = sub.shape[0]
        tp = torch.zeros((bs, fft_h, fft_w), device=dev, dtype=torch.float32)
        tp[:, :h, :w] = (sub - sub.mean(dim=(1, 2), keepdim=True)) * hann
        cross = rfc * torch.fft.rfft2(tp)
        mag = cross.abs()
        eps = torch.clamp(mag.mean(dim=(1, 2), keepdim=True) * 1e-3, min=1e-12)
        pc = torch.fft.fftshift(torch.fft.irfft2(cross / (mag + eps), s=(fft_h, fft_w)), dim=(1, 2))
        flat = pc.flatten(1)
        peak, idx = flat.max(dim=1)
        py, px = idx // fft_w, idx % fft_w

        b_idx = torch.arange(bs, device=dev)
        pxc = px.clamp(1, fft_w - 2)
        pyc = py.clamp(1, fft_h - 2)
        l = pc[b_idx, py, pxc - 1]
        c = pc[b_idx, py, pxc]
        r = pc[b_idx, py, pxc + 1]
        dl = l - 2.0 * c + r
        sub_x = torch.where(dl.abs() > 1e-12, torch.clamp((l - r) / (2.0 * dl + 1e-12), -0.6, 0.6), torch.zeros_like(dl))
        u = pc[b_idx, pyc - 1, px]
        c2 = pc[b_idx, pyc, px]
        dn = pc[b_idx, pyc + 1, px]
        du = u - 2.0 * c2 + dn
        sub_y = torch.where(du.abs() > 1e-12, torch.clamp((u - dn) / (2.0 * du + 1e-12), -0.6, 0.6), torch.zeros_like(du))

        # Approximate PSR cleanly on GPU using global mean/std excluding peak neighborhood energy
        total_sum = flat.sum(dim=1)
        total_sq = (flat * flat).sum(dim=1)
        cnt = float(fft_h * fft_w)
        # Subtract peak contribution to stabilize sidelobe std estimate
        side_mean = (total_sum - peak) / max(1.0, cnt - 1.0)
        side_var = torch.clamp((total_sq - peak * peak) / max(1.0, cnt - 1.0) - side_mean * side_mean, min=1e-12)
        psr = (peak - side_mean) / torch.sqrt(side_var)

        # Cross-power peak is at +(tgt_shift - ref_shift); for forward warp img(x) ~ ref(x + d), negate!
        dx_out[s0 : s0 + chunk] = -((px.float() + sub_x) - cx)
        dy_out[s0 : s0 + chunk] = -((py.float() + sub_y) - cy)
        peak_out[s0 : s0 + chunk] = peak
        psr_out[s0 : s0 + chunk] = psr

    return dx_out, dy_out, peak_out, psr_out


def _gaussian_smooth_2d_gpu(imgs: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian smooth on (N, H, W) tensor (or (H, W) squeezed back)."""
    squeeze = imgs.ndim == 2
    x = imgs.unsqueeze(0) if squeeze else imgs
    if sigma <= 0.1:
        return imgs
    rad = max(1, min(12, math.ceil(2.5 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    k = k / k.sum()
    u = x.unsqueeze(1)
    u = F.conv2d(F.pad(u, (rad, rad, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    u = F.conv2d(F.pad(u, (0, 0, rad, rad), mode="replicate"), k.view(1, 1, -1, 1))
    u = u.squeeze(1)
    return u[0] if squeeze else u


def _batched_pair_fft_shift_gpu(
    imgs_g: torch.Tensor,
    hann: torch.Tensor,
    fft_h: int,
    fft_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes adjacent frame-to-frame FFT shift: img[k](x) ~ img[k-1](x + d_step[k]).
    At 25 fps, adjacent handheld frames move only 1-3px even across 60px total drift!
    """
    n, h, w = imgs_g.shape
    dev = imgs_g.device
    dx_step = torch.zeros(n, device=dev, dtype=torch.float32)
    dy_step = torch.zeros(n, device=dev, dtype=torch.float32)
    peak_step = torch.ones(n, device=dev, dtype=torch.float32)
    if n < 2:
        return dx_step, dy_step, peak_step

    cx, cy = fft_w // 2, fft_h // 2
    chunk = 256
    for s0 in range(1, n, chunk):
        s1 = min(n, s0 + chunk)
        bs = s1 - s0
        prev_im = imgs_g[s0 - 1 : s1 - 1]
        cur_im = imgs_g[s0:s1]
        pp = torch.zeros((bs, fft_h, fft_w), device=dev, dtype=torch.float32)
        cp = torch.zeros((bs, fft_h, fft_w), device=dev, dtype=torch.float32)
        pp[:, :h, :w] = (prev_im - prev_im.mean(dim=(1, 2), keepdim=True)) * hann
        cp[:, :h, :w] = (cur_im - cur_im.mean(dim=(1, 2), keepdim=True)) * hann
        cross = torch.conj(torch.fft.rfft2(pp)) * torch.fft.rfft2(cp)
        mag = cross.abs()
        eps = torch.clamp(mag.mean(dim=(1, 2), keepdim=True) * 1e-3, min=1e-12)
        pc = torch.fft.fftshift(torch.fft.irfft2(cross / (mag + eps), s=(fft_h, fft_w)), dim=(1, 2))
        flat = pc.flatten(1)
        peak, idx = flat.max(dim=1)
        py, px = idx // fft_w, idx % fft_w
        b_idx = torch.arange(bs, device=dev)
        pxc, pyc = px.clamp(1, fft_w - 2), py.clamp(1, fft_h - 2)
        l, c, r = pc[b_idx, py, pxc - 1], pc[b_idx, py, pxc], pc[b_idx, py, pxc + 1]
        dl = l - 2.0 * c + r
        sub_x = torch.where(dl.abs() > 1e-12, torch.clamp((l - r) / (2.0 * dl + 1e-12), -0.6, 0.6), torch.zeros_like(dl))
        u, c2, dn = pc[b_idx, pyc - 1, px], pc[b_idx, pyc, px], pc[b_idx, pyc + 1, px]
        du = u - 2.0 * c2 + dn
        sub_y = torch.where(du.abs() > 1e-12, torch.clamp((u - dn) / (2.0 * du + 1e-12), -0.6, 0.6), torch.zeros_like(du))
        dx_step[s0:s1] = -((px.float() + sub_x) - cx)
        dy_step[s0:s1] = -((py.float() + sub_y) - cy)
        peak_step[s0:s1] = peak
    return dx_step, dy_step, peak_step


def _ic_gn_se2_masked_gpu(
    tpl: torch.Tensor,
    imgs: torch.Tensor,
    dx0: torch.Tensor,
    dy0: torch.Tensor,
    th0: torch.Tensor,
    xx_g: torch.Tensor,
    yy_g: torch.Tensor,
    iters: int = 6,
    fit_rot: bool = True,
    max_rot_rad: float = math.radians(4.0),
    max_step_px: float = 2.0,
    border_margin: float = 3.0,
    stride: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Valid-overlap-masked batched GPU Inverse-Compositional Gauss-Newton SE(2) Lucas-Kanade.
    Fits (dx, dy, theta) so img_k(x, y) ~ tpl(R(theta)*(x - c) + c + (dx, dy)),
    computing an exact per-frame 3x3 normal matrix strictly over in-bounds overlapping pixels
    so drifted handheld frames NEVER suffer border-clamped smear bias!
    """
    n, h, w = imgs.shape
    dev = tpl.device
    dx = dx0.clone()
    dy = dy0.clone()
    th = th0.clone()
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    tx, ty = xx_g - cx, yy_g - cy

    # Template gradients on full interior (used with per-frame valid mask!)
    gx_full = F.pad((tpl[1:-1, 2:] - tpl[1:-1, :-2]) * 0.5, (1, 1, 1, 1))
    gy_full = F.pad((tpl[2:, 1:-1] - tpl[:-2, 1:-1]) * 0.5, (1, 1, 1, 1))
    irot_full = -ty * gx_full + tx * gy_full

    # Optional spatial stride on coarse pyramid levels for instant speed
    ys_s = slice(None, None, stride)
    xs_s = slice(None, None, stride)
    tx_s = tx[ys_s, xs_s]
    ty_s = ty[ys_s, xs_s]
    imgs_s = imgs[:, ys_s, xs_s]
    hs, ws = tx_s.shape

    inv_wm1 = 2.0 / max(1, w - 1)
    inv_hm1 = 2.0 / max(1, h - 1)
    bm = float(border_margin)
    min_valid_px = max(64, int(0.18 * hs * ws))
    # Pre-zero-mean inside valid mask keeps residual robust to slight exposure shifts
    tpl_4d = torch.stack([tpl, gx_full, gy_full, irot_full], dim=0).unsqueeze(0)  # (1, 4, H, W)
    eye_d = torch.eye(3 if fit_rot else 2, device=dev, dtype=torch.float32)

    chunk = 128 if stride == 1 else 256
    for _ in range(iters):
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            bs = s1 - s0
            ca = torch.cos(th[s0:s1])[:, None, None]
            sa = torch.sin(th[s0:s1])[:, None, None]
            rx = cx + ca * tx_s[None] - sa * ty_s[None] + dx[s0:s1, None, None]
            ry = cy + sa * tx_s[None] + ca * ty_s[None] + dy[s0:s1, None, None]
            valid = ((rx >= bm) & (rx <= (w - 1.0 - bm)) & (ry >= bm) & (ry <= (h - 1.0 - bm))).float()
            grid = torch.stack([rx * inv_wm1 - 1.0, ry * inv_hm1 - 1.0], dim=-1)
            sampled = F.grid_sample(
                tpl_4d.expand(bs, 4, h, w),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            pred = sampled[:, 0]
            j0 = sampled[:, 1] * valid
            j1 = sampled[:, 2] * valid
            # Remove per-frame overlap mean offset so slight framing/flicker brightness never pulls pose!
            v_cnt = torch.clamp(valid.sum(dim=(1, 2), keepdim=True), min=1.0)
            res = imgs_s[s0:s1] - pred
            res_mean = (res * valid).sum(dim=(1, 2), keepdim=True) / v_cnt
            res_w = (res - res_mean) * valid

            if fit_rot:
                j2 = sampled[:, 3] * valid
                h00 = (j0 * j0).sum(dim=(1, 2))
                h01 = (j0 * j1).sum(dim=(1, 2))
                h02 = (j0 * j2).sum(dim=(1, 2))
                h11 = (j1 * j1).sum(dim=(1, 2))
                h12 = (j1 * j2).sum(dim=(1, 2))
                h22 = (j2 * j2).sum(dim=(1, 2))
                g0 = (j0 * res_w).sum(dim=(1, 2))
                g1 = (j1 * res_w).sum(dim=(1, 2))
                g2 = (j2 * res_w).sum(dim=(1, 2))
                h_mat = torch.stack([
                    torch.stack([h00, h01, h02], dim=-1),
                    torch.stack([h01, h11, h12], dim=-1),
                    torch.stack([h02, h12, h22], dim=-1),
                ], dim=-2)
                g_vec = torch.stack([g0, g1, g2], dim=-1).unsqueeze(-1)
                reg = torch.clamp((h00 + h11) * 1e-4, min=1e-6)[:, None, None] * eye_d[None]
                step = torch.linalg.solve(h_mat + reg, g_vec).squeeze(-1)
            else:
                h00 = (j0 * j0).sum(dim=(1, 2))
                h01 = (j0 * j1).sum(dim=(1, 2))
                h11 = (j1 * j1).sum(dim=(1, 2))
                g0 = (j0 * res_w).sum(dim=(1, 2))
                g1 = (j1 * res_w).sum(dim=(1, 2))
                h_mat = torch.stack([
                    torch.stack([h00, h01], dim=-1),
                    torch.stack([h01, h11], dim=-1),
                ], dim=-2)
                g_vec = torch.stack([g0, g1], dim=-1).unsqueeze(-1)
                reg = torch.clamp((h00 + h11) * 1e-4, min=1e-6)[:, None, None] * eye_d[None]
                step = torch.linalg.solve(h_mat + reg, g_vec).squeeze(-1)

            good_v = (v_cnt.squeeze(-1).squeeze(-1) >= min_valid_px).float()
            # Forward-compositional update on warped template coordinates:
            # p_new = R(dth)*p + d => dx += step_x, dy += step_y, th += step_th
            dx[s0:s1] += torch.clamp(step[:, 0], -max_step_px, max_step_px) * good_v
            dy[s0:s1] += torch.clamp(step[:, 1], -max_step_px, max_step_px) * good_v
            if fit_rot:
                th[s0:s1] = torch.clamp(th[s0:s1] + torch.clamp(step[:, 2], -0.02, 0.02) * good_v, -max_rot_rad, max_rot_rad)
    return dx, dy, th


def _recenter_se2_to_ref(
    dx: torch.Tensor, dy: torch.Tensor, th: torch.Tensor, cx: float, cy: float, ref_pos: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact SE(2) pose re-centering relative to frame `ref_pos`:
      For img_k(p) ~ tpl(T_k p) and img_r(p) ~ tpl(T_r p), compute T_rel = T_r^{-1} o T_k
      so img_k(p) ~ img_r(T_rel p) with zero lever-arm rotation error!
    """
    if ref_pos < 0 or ref_pos >= len(dx):
        return dx, dy, th
    th_r = th[ref_pos]
    dx_r = dx[ref_pos]
    dy_r = dy[ref_pos]
    cr = torch.cos(th_r)
    sr = torch.sin(th_r)
    # T_k(p) = R_k*(p-c) + c + d_k; T_r^{-1}(q) = R_r^T*(q - c - d_r) + c
    # => T_rel(p) = R(th_k - th_r)*(p - c) + c + R_r^T*(d_k - d_r)
    ddx = dx - dx_r
    ddy = dy - dy_r
    dx_rel = cr * ddx + sr * ddy
    dy_rel = -sr * ddx + cr * ddy
    th_rel = th - th_r
    return dx_rel, dy_rel, th_rel


def stack_raw_bayer_mfsr_gpu(
    raw_frames: list[bytes],
    fmetas: list[dict[str, Any]],
    ccm: Optional[np.ndarray],
    shading_map: Optional[np.ndarray],
    shading_cols: int,
    shading_rows: int,
    config: dict[str, Any],
    device: torch.device,
    on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """
    Physics-based inverse-model Raw-Bayer Multi-Frame Super-Resolution (MFSR) solver on GPU.

    Unlike single-pass Drizzle + pre-CCM demosaic + blind RL, this solver:
      1. Stays in pure un-demosaiced, pre-CCM sensor-linear Bayer space during reconstruction.
      2. Aligns all frames with batched GPU FFT phase correlation + 2-pass Inverse-Compositional
         Gauss-Newton SE(2) (translation + rotation) Lucas-Kanade against an aligned mean template.
      3. Normalizes per-frame temporal brightness flicker (or true HDR exposure + saturation weights).
      4. Jointly calibrates the real camera's per-channel anisotropic optical PSF (R/G/B sig_x, sig_y)
         directly from the raw Bayer data (Phase A), then freezes it for fast full-burst solving (Phase B).
      5. Solves the exact forward sensor model with Pseudo-Huber robust loss + luminance &
         cross-channel chroma-difference Charbonnier TV using Adam + CosineAnnealingLR.
      6. Applies CCM, highlight neutralization, and progressive Lanczos-4 zoom strictly AFTER solving.
    Zero AI / zero generative invention — 100% forward optical physics.
    """
    t0 = time.perf_counter()
    n_frames = len(raw_frames)
    if n_frames == 0:
        raise ValueError("No raw frames to stack")

    cw = int(config["cropWidth"])
    ch = int(config["cropHeight"])
    full_w = int(config.get("fullWidth", cw))
    full_h = int(config.get("fullHeight", ch))
    cfa = int(config.get("cfa", 0))
    rot_deg = int(config.get("rotationDegrees", 0))
    bl = config.get("blackLevels", [0.0, 0.0, 0.0, 0.0])
    wl = float(config.get("whiteLevel", 1023.0))
    target_zoom = int(config.get("targetZoom", 32))
    sharpen_amt = float(config.get("sharpening", 0.35))
    hdr_mode = bool(config.get("hdrBracketing", False))
    mode = config.get("mode", "PRECISION")

    def emit(phase: str, acc: int, rej_b: int, rej_a: int, detail: str, frac: float, avg_shift: float = 0.0, avg_rot: float = 0.0):
        if on_progress:
            elapsed = max(0.05, time.perf_counter() - t0)
            on_progress({
                "phase": phase,
                "captured": n_frames,
                "target": int(config.get("targetFrames", n_frames)),
                "accepted": acc,
                "rejectedBlur": rej_b,
                "rejectedAlign": rej_a,
                "detail": detail,
                "progress": float(max(0.0, min(1.0, frac))),
                "fps": float(n_frames / elapsed),
                "avgShiftPx": float(avg_shift),
                "avgRotDeg": float(avg_rot),
            })

    emit("WARMUP", 0, 0, 0, f"Loading {n_frames} raw Bayer frames to {device}", 0.14)
    y_all, pre_all, r_m, g_m, b_m, cfa_rot = _prepare_bayer_stack_gpu(
        raw_frames, fmetas, cw, ch, cfa, bl, wl, rot_deg, full_w, full_h,
        shading_map, shading_cols, shading_rows, device, suppress_hot=True,
    )
    _, h, w = y_all.shape
    on_gpu_all = y_all.device.type == "cuda"

    # Build Bayer masks + fast GPU bilinear demosaic kernels (used ONLY for alignment, scoring, init & F0 ref)
    r_mt = torch.from_numpy(r_m.astype(np.float32)).to(device)
    g_mt = torch.from_numpy(g_m.astype(np.float32)).to(device)
    b_mt = torch.from_numpy(b_m.astype(np.float32)).to(device)
    masks_3 = torch.stack([r_mt, g_mt, b_mt], dim=0)
    gk = torch.tensor([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], device=device).view(1, 1, 3, 3)
    rbk = torch.tensor([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], device=device).view(1, 1, 3, 3)

    def demosaic_g_batch(yb: torch.Tensor) -> torch.Tensor:
        gd = F.conv2d(F.pad((yb * g_mt).unsqueeze(1), (1, 1, 1, 1), mode="reflect"), gk).squeeze(1)
        return torch.where(g_mt > 0.5, yb, gd)

    def demosaic_rgb_single(yb_2d: torch.Tensor) -> torch.Tensor:
        u = yb_2d.unsqueeze(0).unsqueeze(0)
        gd = F.conv2d(F.pad(u * g_mt, (1, 1, 1, 1), mode="reflect"), gk)[0, 0]
        rd = F.conv2d(F.pad(u * r_mt, (1, 1, 1, 1), mode="reflect"), rbk)[0, 0]
        bd = F.conv2d(F.pad(u * b_mt, (1, 1, 1, 1), mode="reflect"), rbk)[0, 0]
        return torch.stack([
            torch.where(r_mt > 0.5, yb_2d, rd),
            torch.where(g_mt > 0.5, yb_2d, gd),
            torch.where(b_mt > 0.5, yb_2d, bd),
        ], dim=0)

    # Exposure scales (for HDR bracketing) + automatic detection if Camera2 returned stale metadata.
    # For non-HDR bursts, defer flicker gain normalization until AFTER alignment so handheld framing
    # drift (a bright sign sliding in/out of the crop) never corrupts brightness normalization!
    exp_scales = np.array([float(m.get("exposureScale", 1.0)) for m in fmetas], dtype=np.float32)
    exp_scales = np.clip(np.where(np.isfinite(exp_scales) & (exp_scales > 0.01), exp_scales, 1.0), 0.0625, 16.0)

    g_dem_list = []
    scores = np.empty(n_frames, dtype=np.float64)
    lum85 = np.empty(n_frames, dtype=np.float32)
    lum50 = np.empty(n_frames, dtype=np.float32)
    sat_fracs = np.empty(n_frames, dtype=np.float32)
    frame_stds = np.empty(n_frames, dtype=np.float32)
    for s0 in range(0, n_frames, 128):
        yb = y_all[s0 : s0 + 128].to(device)
        pb = pre_all[s0 : s0 + 128].to(device)
        gd = demosaic_g_batch(yb)
        sat_fracs[s0 : s0 + 128] = (pb >= 0.96).float().mean(dim=(1, 2)).cpu().numpy()
        frame_stds[s0 : s0 + 128] = pb.std(dim=(1, 2)).cpu().numpy()
        gd_sc = gd * (1.0 / torch.clamp(gd.mean(dim=(1, 2), keepdim=True), min=0.01)) if hdr_mode else gd
        scores[s0 : s0 + 128] = _sharpness_scores_gpu(gd_sc).cpu().numpy()
        if hdr_mode:
            flat_g = gd[:, :: max(1, h // 48), :: max(1, w // 48)].flatten(1)
            lum85[s0 : s0 + 128] = torch.quantile(flat_g, 0.85, dim=1).cpu().numpy()
            lum50[s0 : s0 + 128] = torch.quantile(flat_g, 0.50, dim=1).cpu().numpy()
        if on_gpu_all:
            g_dem_list.append(gd)
    g_all = torch.cat(g_dem_list, dim=0) if on_gpu_all else None

    # Exclude dead blown-out white or pitch-flat frames BEFORE picking F0 or computing median sharpness!
    # (Prevents a 93% clipped frame from getting a bogus high lap_var/int_var sharpness score!)
    usable_mask = (sat_fracs < (0.55 if hdr_mode else 0.85)) & (frame_stds >= 0.004)
    if int(usable_mask.sum()) < 2:
        usable_mask = frame_stds >= 0.001
    if int(usable_mask.sum()) < 1:
        usable_mask[:] = True
    usable_idx = np.where(usable_mask)[0]

    # Initial sharpness pick (preferring clean unclipped 0 EV / well-exposed frames in HDR mode!)
    if hdr_mode:
        has_real_exp_meta = bool(np.any(np.abs(np.log(exp_scales[usable_idx])) > 0.2))
        if has_real_exp_meta:
            order = sorted(
                [int(i) for i in usable_idx],
                key=lambda i: (
                    abs(math.log(float(exp_scales[i]))) > 0.35,
                    sat_fracs[i] >= 0.05,
                    sat_fracs[i] >= 0.25,
                    -scores[i],
                ),
            )
        else:
            # No metadata: pick the sharpest unclipped frame closest to ideal ~0.22 midtone linear!
            order = sorted(
                [int(i) for i in usable_idx],
                key=lambda i: (
                    sat_fracs[i] >= 0.05,
                    sat_fracs[i] >= 0.25,
                    lum50[i] < 0.06,
                    abs(math.log(max(float(lum50[i]), 1e-3) / 0.22)),
                    -scores[i],
                ),
            )
    else:
        order = [int(i) for i in usable_idx[np.argsort(-scores[usable_idx])]]
    ref_init_idx = int(order[0])
    ref_sharp = max(float(scores[ref_init_idx]), 1e-12)
    med_score = float(np.median(scores[usable_idx]))

    # Exposure normalization for HDR brackets (non-HDR flicker gain is solved in overlap space after alignment!)
    gain_norm = np.ones(n_frames, dtype=np.float32)
    if hdr_mode:
        # Check if Camera2 sent real exposure metadata or stale 1.0s
        has_real_exp = bool(np.any(np.abs(np.log(exp_scales[usable_idx])) > 0.2))
        if not has_real_exp:
            # Estimate relative exposure from clean unsaturated median luminance (anchored to well-exposed F0!)
            ref_l50 = max(float(lum50[ref_init_idx]), 0.02)
            for i in usable_idx:
                if lum50[i] > 0.006 and sat_fracs[i] < 0.35:
                    ratio = ref_l50 / float(lum50[i])
                    if ratio > 1.25 or ratio < 0.80:
                        exp_scales[i] = float(np.clip(ratio, 0.0625, 16.0))
                elif sat_fracs[i] >= 0.35 and lum50[i] > 0.05:
                    ratio = ref_l50 / float(lum50[i])
                    exp_scales[i] = float(np.clip(ratio, 0.0625, 1.0))
        for i in range(n_frames):
            gain_norm[i] = 1.0 / float(exp_scales[i])

    gain_t = torch.from_numpy(gain_norm).to(y_all.device)
    y_norm = y_all / gain_t[:, None, None]
    g_norm_all = (g_all / gain_t[:, None, None]) if (on_gpu_all and g_all is not None) else None

    # Lucky-imaging blur gate anchored to global median sharpness of usable frames
    relaxed_thr = med_score * (0.30 if hdr_mode else 0.65)
    strict_thr = med_score * 0.85 if (not hdr_mode and len(usable_idx) >= 256) else relaxed_thr
    keep_mask = usable_mask & (scores >= strict_thr)
    if int(keep_mask.sum()) < max(16, len(usable_idx) // 4):
        keep_mask = usable_mask & (scores >= relaxed_thr)
    keep_mask[ref_init_idx] = True
    rej_blur_idx = np.where(~keep_mask)[0]
    cand_idx = np.where(keep_mask)[0]
    rej_blur = int(len(rej_blur_idx))

    if g_norm_all is not None:
        g_cand = g_norm_all[torch.from_numpy(cand_idx).to(device)]
    else:
        g_chunks = []
        for s0 in range(0, len(cand_idx), 128):
            ci = cand_idx[s0 : s0 + 128]
            yb = y_norm[ci].to(device)
            g_chunks.append(demosaic_g_batch(yb))
        g_cand = torch.cat(g_chunks, dim=0)

    n_cand = len(cand_idx)
    emit("STREAMING", 0, rej_blur, 0, f"GPU Pyramid SE(2) aligning {n_cand} frames", 0.24)
    t_align_start = time.perf_counter()

    # Use log1p compression during HDR alignment so -2/0/+2 EV brackets match contrast cleanly!
    g_align = torch.log1p(8.0 * torch.clamp(g_cand, 0.0, 2.0)) if hdr_mode else g_cand
    fft_h = 1 << math.ceil(math.log2(max(32, h)))
    fft_w = 1 << math.ceil(math.log2(max(32, w)))
    wx = torch.hann_window(w, periodic=False, device=device, dtype=torch.float32)
    wy = torch.hann_window(h, periodic=False, device=device, dtype=torch.float32)
    hann = wy[:, None] * wx[None, :]
    max_shift_px = min(w, h) * 0.45

    # Choose median-pose sharpest reference so handheld drift splits symmetrically (+/-20px instead of 0..+46px!)
    # First get rough FFT shifts against sharpest frame AND chained adjacent-frame FFT for large handheld drift.
    g_coarse_4 = _gaussian_smooth_2d_gpu(g_align, 2.8)
    ref_init_pos = int(np.searchsorted(cand_idx, ref_init_idx))
    dx_r0, dy_r0, pk_r0, psr_r0 = _batched_fft_phase_corr_gpu(g_coarse_4[ref_init_pos], g_coarse_4, hann, fft_h, fft_w)

    # Check if burst has large handheld drift (e.g., p95 shift > 6px); if so, select median-pose sharp frame as F0!
    r0_mag = torch.hypot(dx_r0, dy_r0)
    is_handheld_drift = bool(torch.quantile(r0_mag, 0.90).item() > 5.0)
    if is_handheld_drift and n_cand >= 16:
        # Compute adjacent-frame chained trajectory for frames where direct FFT might jump/miss
        dx_step, dy_step, _ = _batched_pair_fft_shift_gpu(g_coarse_4, hann, fft_h, fft_w)
        # Anchor chain to sharpest frame & detect jumps > 12px from chained trajectory
        step_mag = torch.hypot(dx_step, dy_step)
        dx_step = torch.where(step_mag <= 18.0, dx_step, torch.zeros_like(dx_step))
        dy_step = torch.where(step_mag <= 18.0, dy_step, torch.zeros_like(dy_step))
        dx_chain = torch.cumsum(dx_step, dim=0)
        dy_chain = torch.cumsum(dy_step, dim=0)
        dx_chain = dx_chain - dx_chain[ref_init_pos]
        dy_chain = dy_chain - dy_chain[ref_init_pos]

        # Pick median (dx, dy) among top-sharpest 35% of candidates (preferring 0 EV in HDR)
        good_med = (r0_mag <= max_shift_px) & (psr_r0 >= 4.0)
        if int(good_med.sum().item()) >= 8:
            med_dx = float(torch.median(dx_r0[good_med]).item())
            med_dy = float(torch.median(dy_r0[good_med]).item())
            cand_scores = scores[cand_idx]
            top_thr = float(np.percentile(cand_scores, 65))
            best_pos = ref_init_pos
            best_dist = float("inf")
            for p_i in np.where(good_med.cpu().numpy())[0]:
                if cand_scores[p_i] < top_thr:
                    continue
                if hdr_mode and abs(math.log(float(exp_scales[cand_idx[p_i]]))) > 0.35:
                    continue
                dist = math.hypot(float(dx_r0[p_i].item()) - med_dx, float(dy_r0[p_i].item()) - med_dy)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = int(p_i)
            ref_g_pos = best_pos
            ref_idx = int(cand_idx[ref_g_pos])
            # Re-run direct FFT relative to median-pose ref_idx
            dx0, dy0, peaks, psrs = _batched_fft_phase_corr_gpu(g_coarse_4[ref_g_pos], g_coarse_4, hann, fft_h, fft_w)
            # Fill any wild FFT outliers with the chained trajectory anchored to ref_g_pos
            dx_ch = dx_chain - dx_chain[ref_g_pos]
            dy_ch = dy_chain - dy_chain[ref_g_pos]
            bad_fft = (torch.hypot(dx0, dy0) > max_shift_px) | (psrs < 3.5)
            dx0 = torch.where(bad_fft, dx_ch, dx0)
            dy0 = torch.where(bad_fft, dy_ch, dy0)
        else:
            ref_g_pos = ref_init_pos
            ref_idx = ref_init_idx
            dx0, dy0, peaks, psrs = dx_r0, dy_r0, pk_r0, psr_r0
    else:
        ref_g_pos = ref_init_pos
        ref_idx = ref_init_idx
        dx0, dy0, peaks, psrs = dx_r0, dy_r0, pk_r0, psr_r0

    ref_sharp = max(float(scores[ref_idx]), 1e-12)
    yy_g, xx_g = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    tx_, ty_ = xx_g - cx, yy_g - cy
    inv_wm1 = 2.0 / max(1, w - 1)
    inv_hm1 = 2.0 / max(1, h - 1)

    shift_mag0 = torch.hypot(dx0, dy0)
    dx0 = torch.where(shift_mag0 <= max_shift_px, dx0, torch.zeros_like(dx0))
    dy0 = torch.where(shift_mag0 <= max_shift_px, dy0, torch.zeros_like(dy0))

    # 3-level valid-overlap-masked Gaussian pyramid SE(2) alignment!
    # Coarse σ=3.5 (stride 2) prevents jumping to adjacent text lines on handheld shakes,
    # mid σ=1.5 refines translation+rotation, fine σ=0.5 locks sub-0.02px precision!
    g_mid = _gaussian_smooth_2d_gpu(g_align, 1.4)
    g_fine = _gaussian_smooth_2d_gpu(g_align, 0.5)
    th0 = torch.zeros_like(dx0)
    dx1, dy1, th1 = _ic_gn_se2_masked_gpu(g_coarse_4[ref_g_pos], g_coarse_4, dx0, dy0, th0, xx_g, yy_g, iters=6, fit_rot=False, max_step_px=4.0, border_margin=3.0, stride=2)
    dx1, dy1, th1 = _ic_gn_se2_masked_gpu(g_mid[ref_g_pos], g_mid, dx1, dy1, th1, xx_g, yy_g, iters=6, fit_rot=True, max_step_px=2.0, border_margin=3.0, stride=1)
    dx1, dy1, th1 = _ic_gn_se2_masked_gpu(g_fine[ref_g_pos], g_fine, dx1, dy1, th1, xx_g, yy_g, iters=5, fit_rot=True, max_step_px=1.0, border_margin=2.5, stride=1)
    del g_coarse_4

    # Build valid-overlap-weighted noise-free mean template (padding_mode="zeros" — ZERO border smear!)
    d_mag1 = torch.hypot(dx1, dy1)
    good_for_tpl = (d_mag1 <= max_shift_px) & (psrs >= (3.5 if hdr_mode else 4.5))
    if int(good_for_tpl.sum().item()) < max(4, n_cand // 4):
        good_for_tpl = d_mag1 <= max_shift_px
    tpl_idx = torch.where(good_for_tpl)[0]
    tpl_acc = torch.zeros((h, w), device=device, dtype=torch.float32)
    tpl_w = torch.zeros((h, w), device=device, dtype=torch.float32)
    for s0 in range(0, len(tpl_idx), 128):
        bi = tpl_idx[s0 : s0 + 128]
        cai = torch.cos(th1[bi])[:, None, None]
        sai = torch.sin(th1[bi])[:, None, None]
        dxi = dx1[bi, None, None]
        dyi = dy1[bi, None, None]
        rx = cx + cai * (tx_[None] - dxi) + sai * (ty_[None] - dyi)
        ry = cy - sai * (tx_[None] - dxi) + cai * (ty_[None] - dyi)
        val_m = ((rx >= 2.0) & (rx <= w - 3.0) & (ry >= 2.0) & (ry <= h - 3.0)).float().unsqueeze(1)
        grid = torch.stack([rx * inv_wm1 - 1.0, ry * inv_hm1 - 1.0], dim=-1)
        tpl_acc += (F.grid_sample(g_align[bi].unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True) * val_m).sum(0).squeeze(0)
        tpl_w += val_m.sum(0).squeeze(0)
    tpl_mean = torch.where(tpl_w >= 1.0, tpl_acc / torch.clamp(tpl_w, min=1.0), g_align[ref_g_pos])

    # Pass 2: Refine all frames against the noise-free masked mean template (mid -> fine)
    tpl_mid = _gaussian_smooth_2d_gpu(tpl_mean, 1.3)
    tpl_fine = _gaussian_smooth_2d_gpu(tpl_mean, 0.5)
    dx2, dy2, th2 = _ic_gn_se2_masked_gpu(tpl_mid, g_mid, dx1, dy1, th1, xx_g, yy_g, iters=5, fit_rot=True, max_step_px=2.0, border_margin=3.0, stride=1)
    dx2, dy2, th2 = _ic_gn_se2_masked_gpu(tpl_fine, g_fine, dx2, dy2, th2, xx_g, yy_g, iters=6, fit_rot=True, max_step_px=1.0, border_margin=2.5, stride=1)
    del g_mid, g_fine, tpl_mid, tpl_fine

    # Compute exact valid-overlap NCC & overlap fraction (and for non-HDR, overlap-only gain ratio!)
    nccs = torch.empty(n_cand, device=device, dtype=torch.float32)
    ov_frac = torch.empty(n_cand, device=device, dtype=torch.float32)
    ov_gains = torch.ones(n_cand, device=device, dtype=torch.float32)
    tpl_lin_for_gain = tpl_mean if not hdr_mode else None
    for s0 in range(0, n_cand, 128):
        s1 = min(n_cand, s0 + 128)
        bs = s1 - s0
        cai = torch.cos(th2[s0:s1])[:, None, None]
        sai = torch.sin(th2[s0:s1])[:, None, None]
        rx = cx + cai * tx_[None] - sai * ty_[None] + dx2[s0:s1, None, None]
        ry = cy + sai * tx_[None] + cai * ty_[None] + dy2[s0:s1, None, None]
        valid = ((rx >= 2.5) & (rx <= w - 3.5) & (ry >= 2.5) & (ry <= h - 3.5)).float()
        grid = torch.stack([rx * inv_wm1 - 1.0, ry * inv_hm1 - 1.0], dim=-1)
        pred = F.grid_sample(tpl_mean[None, None].expand(bs, 1, h, w), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(1)
        im_s = g_align[s0:s1]
        v_cnt = torch.clamp(valid.sum(dim=(1, 2)), min=1.0)
        ov_frac[s0:s1] = v_cnt / float(h * w)
        im_mu = (im_s * valid).sum(dim=(1, 2), keepdim=True) / v_cnt[:, None, None]
        pr_mu = (pred * valid).sum(dim=(1, 2), keepdim=True) / v_cnt[:, None, None]
        im_zm = (im_s - im_mu) * valid
        pr_zm = (pred - pr_mu) * valid
        num = (im_zm * pr_zm).sum(dim=(1, 2))
        den = torch.sqrt((im_zm * im_zm).sum(dim=(1, 2)) * (pr_zm * pr_zm).sum(dim=(1, 2))) + 1e-12
        nccs[s0:s1] = num / den
        if tpl_lin_for_gain is not None:
            # Least-squares multiplicative gain strictly inside the valid overlap region!
            g_num = (im_s * pred * valid).sum(dim=(1, 2))
            g_den = (pred * pred * valid).sum(dim=(1, 2)) + 1e-8
            ov_gains[s0:s1] = torch.clamp(g_num / g_den, 0.80, 1.25)

    # Adaptive NCC rejection gate anchored to burst's own 75th-percentile NCC
    min_ov = 0.35 if is_handheld_drift else 0.70
    p75_ncc = float(torch.quantile(nccs, 0.75).item())
    if hdr_mode:
        min_ncc = max(0.60, p75_ncc - 0.18)
        min_psr = 3.5
        min_peak = 0.004
    else:
        min_ncc = max(0.75, p75_ncc - 0.12)
        min_psr = 4.0 if is_handheld_drift else 5.5
        min_peak = 0.006 if is_handheld_drift else 0.008

    d_mag2 = torch.hypot(dx2, dy2)
    acc_local = (ov_frac >= min_ov) & (d_mag2 <= max_shift_px) & (nccs >= min_ncc) & ((psrs >= min_psr) | (nccs >= 0.92))
    acc_local[ref_g_pos] = True
    # Safety: never reject nearly the entire burst if scene is low-contrast Moon/night sky
    if int(acc_local.sum().item()) < max(16, n_cand // 4):
        acc_local = (ov_frac >= 0.30) & (d_mag2 <= max_shift_px) & (nccs >= max(0.45, p75_ncc - 0.25))
        acc_local[ref_g_pos] = True

    acc_pos = torch.where(acc_local)[0]
    rej_pos = torch.where(~acc_local)[0]
    rej_align = int(len(rej_pos))
    acc_global_np = cand_idx[acc_pos.cpu().numpy()]
    accepted = int(len(acc_global_np))

    dx_acc = dx2[acc_pos]
    dy_acc = dy2[acc_pos]
    th_acc = th2[acc_pos]
    ncc_acc = nccs[acc_pos]
    # Exact SE(2) re-centering onto reference frame F0 (no lever-arm rotation error on handheld bursts!)
    ref_in_acc = int(np.searchsorted(acc_global_np, ref_idx))
    if ref_in_acc < accepted and acc_global_np[ref_in_acc] == ref_idx:
        dx_acc, dy_acc, th_acc = _recenter_se2_to_ref(dx_acc, dy_acc, th_acc, cx, cy, ref_in_acc)
    ca_acc = torch.cos(th_acc)
    sa_acc = torch.sin(th_acc)

    # Apply overlap-measured gain normalization for non-HDR bursts (fixes +/-2.5% flicker & +/-6% framing drift!)
    if not hdr_mode:
        ov_g_acc = ov_gains[acc_pos].cpu().numpy()
        ov_g_med = max(1e-4, float(np.median(ov_g_acc)))
        ov_g_acc = np.clip(ov_g_acc / ov_g_med, 0.80, 1.25).astype(np.float32)
        gain_norm[acc_global_np] = ov_g_acc
        gain_t = torch.from_numpy(gain_norm).to(y_all.device)
        y_norm = y_all / gain_t[:, None, None]

    # Frame sharpness weights (sharpest frames lead the forward-model fit!)
    acc_scores = scores[acc_global_np]
    rel_scores = np.clip(acc_scores / ref_sharp, 0.25, 1.0)
    fw_np = np.ones(accepted, dtype=np.float32) if hdr_mode else (rel_scores ** 2).astype(np.float32)
    fw_t = torch.from_numpy(fw_np).to(device)
    acc_global_t = torch.from_numpy(acc_global_np).to(y_all.device)

    non_ref = max(1, accepted - 1)
    avg_shift = float(torch.hypot(dx_acc, dy_acc).sum().item() / non_ref) if accepted > 1 else 0.0
    avg_rot = float(th_acc.abs().sum().item() * (180.0 / math.pi) / non_ref) if accepted > 1 else 0.0
    t_align = time.perf_counter() - t_align_start

    # Release large alignment temporaries
    del g_align, g_cand, g_all, g_norm_all, tpl_mean, tpl_acc, tpl_w

    # Build sensor-linear RGB aligned mean initialization (EXACT valid-overlap weighted, zero border smear!)
    ref_rgb_s = demosaic_rgb_single(y_norm[ref_idx].to(device))
    rgb_mean = torch.zeros((3, h, w), device=device, dtype=torch.float32)
    w_mean = torch.zeros((1, h, w), device=device, dtype=torch.float32)
    for s0 in range(0, accepted, 64):
        s1 = min(accepted, s0 + 64)
        bi = acc_global_t[s0:s1]
        yb = y_norm[bi].to(device)
        rd = torch.where(r_mt > 0.5, yb, F.conv2d(F.pad((yb * r_mt).unsqueeze(1), (1, 1, 1, 1), mode="reflect"), rbk).squeeze(1))
        gd = torch.where(g_mt > 0.5, yb, F.conv2d(F.pad((yb * g_mt).unsqueeze(1), (1, 1, 1, 1), mode="reflect"), gk).squeeze(1))
        bd = torch.where(b_mt > 0.5, yb, F.conv2d(F.pad((yb * b_mt).unsqueeze(1), (1, 1, 1, 1), mode="reflect"), rbk).squeeze(1))
        stk = torch.stack([rd, gd, bd], dim=1)
        cai = ca_acc[s0:s1, None, None]
        sai = sa_acc[s0:s1, None, None]
        dxi = dx_acc[s0:s1, None, None]
        dyi = dy_acc[s0:s1, None, None]
        rx = cx + cai * (tx_[None] - dxi) + sai * (ty_[None] - dyi)
        ry = cy - sai * (tx_[None] - dxi) + cai * (ty_[None] - dyi)
        val_m = ((rx >= 2.0) & (rx <= w - 3.0) & (ry >= 2.0) & (ry <= h - 3.0)).float().unsqueeze(1)
        grid = torch.stack([rx * inv_wm1 - 1.0, ry * inv_hm1 - 1.0], dim=-1)
        warped = F.grid_sample(stk, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        if hdr_mode:
            pre_b = pre_all[bi].to(device)
            sat_w = torch.where(pre_b >= 0.96, torch.full_like(pre_b, 0.02), torch.ones_like(pre_b))
            sat_w = torch.where(pre_b <= 0.015, sat_w * 0.30, sat_w)
            sat_w = F.grid_sample(sat_w.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True) * val_m
            rgb_mean += (warped * sat_w).sum(0)
            w_mean += sat_w.sum(0)
        else:
            rgb_mean += (warped * val_m).sum(0)
            w_mean += val_m.sum(0)
    rgb_mean = torch.where(w_mean >= 1.0, rgb_mean / torch.clamp(w_mean, min=1.0), ref_rgb_s)

    # Target ROI inside optional overscanned capture (align on full overscan, solve & zoom strictly on target ROI!)
    raw_tw = int(config.get("targetCropWidth", cw))
    raw_th = int(config.get("targetCropHeight", ch))
    if rot_deg % 180 == 90:
        target_w, target_h = min(w, raw_th), min(h, raw_tw)
    else:
        target_w, target_h = min(w, raw_tw), min(h, raw_th)
    has_overscan = target_w < w or target_h < h
    roi_x0 = (w - target_w) // 2
    roi_y0 = (h - target_h) // 2
    halo = min(8, roi_x0, roi_y0) if has_overscan else 0
    win_x0 = roi_x0 - halo
    win_y0 = roi_y0 - halo
    win_w = target_w + 2 * halo
    win_h = target_h + 2 * halo

    # Plan Stage 1 + Stage 2 on the TARGET ROI dimensions (keeps overscan fast & exact output size!)
    plan = plan_two_stage(target_w, target_h, target_zoom, accepted)
    s1_scale = plan["stage1_scale"]
    s1_w = plan["stage1_out_w"]
    s1_h = plan["stage1_out_h"]
    if max(target_w * s1_scale, target_h * s1_scale) > 2048 and s1_scale > 4:
        s1_scale = 4
        s1_w = min(plan["final_w"], target_w * s1_scale)
        s1_h = min(plan["final_h"], target_h * s1_scale)
    hw_hr = win_h * s1_scale
    ww_hr = win_w * s1_scale

    # Compute dynamic VRAM-safe batch size (~14M LR pixels per step keeps 312x312 overscan at bs=128 on 16GB+ GPUs!)
    bs_solve = max(8, min(128, (int(14_000_000 / max(1, h * w)) // 8) * 8))
    if bs_solve > accepted:
        bs_solve = max(1, accepted)

    # Exact pixel-center mapping from sensor pixel (rx, ry) to HR solve window (hw_hr, ww_hr)
    inv_ww_m1 = 2.0 / max(1, ww_hr - 1)
    inv_hw_m1 = 2.0 / max(1, hw_hr - 1)
    half_off = 0.5 * (s1_scale - 1)
    vx_min = float(max(2, win_x0))
    vx_max = float(min(w - 3, win_x0 + win_w - 1))
    vy_min = float(max(2, win_y0))
    vy_max = float(min(h - 3, win_y0 + win_h - 1))

    def get_grid_and_valid_batch(
        loc_idx: torch.Tensor,
        dx_off: torch.Tensor | None = None,
        dy_off: torch.Tensor | None = None,
        th_off: torch.Tensor | None = None,
        scl_off: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if th_off is not None:
            th_b = th_acc[loc_idx] + th_off
            ca_ = torch.cos(th_b)[:, None, None]
            sa_ = torch.sin(th_b)[:, None, None]
        else:
            ca_ = ca_acc[loc_idx, None, None]
            sa_ = sa_acc[loc_idx, None, None]
        dx_b = dx_acc[loc_idx] + dx_off if dx_off is not None else dx_acc[loc_idx]
        dy_b = dy_acc[loc_idx] + dy_off if dy_off is not None else dy_acc[loc_idx]
        if scl_off is not None:
            scl_b = (1.0 + scl_off)[:, None, None]
            rx = cx + scl_b * (ca_ * tx_[None] - sa_ * ty_[None]) + dx_b[:, None, None]
            ry = cy + scl_b * (sa_ * tx_[None] + ca_ * ty_[None]) + dy_b[:, None, None]
        else:
            rx = cx + ca_ * tx_[None] - sa_ * ty_[None] + dx_b[:, None, None]
            ry = cy + sa_ * tx_[None] + ca_ * ty_[None] + dy_b[:, None, None]
        # Valid mask guarantees drifted handheld frames NEVER supervise out-of-bounds border smear
        # and only supervise pixels landing inside the target ROI (+ PSF halo) window!
        valid = ((rx >= vx_min) & (rx <= vx_max) & (ry >= vy_min) & (ry <= vy_max)).float()
        hx = (rx - win_x0) * s1_scale + half_off
        hy = (ry - win_y0) * s1_scale + half_off
        return torch.stack([hx * inv_ww_m1 - 1.0, hy * inv_hw_m1 - 1.0], dim=-1), valid

    # Per-channel separable Gaussian PSF calibration (warmup x -> Phase A joint PSF -> frozen Phase B!)
    # Physical lower bound >= 0.48 * S (diffraction + photosite aperture) prevents the blind-deconv
    # TV trap where sigma shrinks toward a delta instead of actually deconvolving the optical PSF.
    sig_init = float(0.50 * s1_scale)
    sig_min = float(max(1.1, 0.42 * s1_scale))
    sig_max = float(max(2.8, 0.88 * s1_scale))
    r_k = max(5, min(16, math.ceil(2.6 * sig_max)))
    ks = 2 * r_k + 1
    k_coords = torch.arange(-r_k, r_k + 1, device=device, dtype=torch.float32)[None, :]

    rgb_mean_win = rgb_mean[:, win_y0 : win_y0 + win_h, win_x0 : win_x0 + win_w]
    peak_scale = max(0.12, float(torch.quantile(rgb_mean_win.flatten()[:: max(1, rgb_mean_win.numel() // 16384)], 0.995).item()))
    # Scale TV AND Adam learning rate proportionally to signal range so dim -2EV/0EV HDR,
    # daylight, and bright scenes are 100% scale-invariant (prevents zero-clamp ringing vortices!).
    sig_ratio = float(np.clip(peak_scale / 0.33, 0.20, 3.0))
    if accepted >= 256:
        tv_lum_w = 0.00024 * sig_ratio
        tv_chr_w = 0.0018 * sig_ratio
    else:
        tv_lum_w = 0.00045 * sig_ratio
        tv_chr_w = 0.0024 * sig_ratio
    lr_w = 0.025 * sig_ratio
    lr_a = 0.020 * sig_ratio
    lr_b = 0.022 * sig_ratio
    lr_min = 0.0014 * sig_ratio
    x_max = max(0.6, peak_scale * 2.5) if hdr_mode else 1.5
    huber_delta = max(0.010, peak_scale * 0.08)
    huber_d2 = huber_delta * huber_delta
    inv_huber_d2 = 1.0 / huber_d2

    x = F.interpolate(rgb_mean_win.unsqueeze(0), size=(hw_hr, ww_hr), mode="bicubic", align_corners=True).clamp(0.0, x_max).detach().requires_grad_(True)
    sig_xy = torch.full((3, 2), sig_init, device=device, dtype=torch.float32, requires_grad=True)
    # Per-frame residual pose (translation, rotation, scale) and AE gain refinement for Phase B!
    ddx_r = torch.zeros(accepted, device=device, dtype=torch.float32, requires_grad=True)
    ddy_r = torch.zeros(accepted, device=device, dtype=torch.float32, requires_grad=True)
    dth_r = torch.zeros(accepted, device=device, dtype=torch.float32, requires_grad=True)
    dscl_r = torch.zeros(accepted, device=device, dtype=torch.float32, requires_grad=True)
    dgain_r = torch.zeros(accepted, device=device, dtype=torch.float32, requires_grad=True)

    def charbonnier_tv_terms(img_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lum = 0.2126 * img_x[0, 0] + 0.7152 * img_x[0, 1] + 0.0722 * img_x[0, 2]
        ldx = lum[:, 1:] - lum[:, :-1]
        ldy = lum[1:, :] - lum[:-1, :]
        eps_l = (0.002 * sig_ratio) ** 2
        tvl = torch.sqrt(ldx[:-1, :] * ldx[:-1, :] + ldy[:, :-1] * ldy[:, :-1] + eps_l).mean()
        rg = img_x[0, 0] - img_x[0, 1]
        bg = img_x[0, 2] - img_x[0, 1]
        eps_c = (0.002 * sig_ratio) ** 2
        cdx1, cdy1 = rg[:, 1:] - rg[:, :-1], rg[1:, :] - rg[:-1, :]
        cdx2, cdy2 = bg[:, 1:] - bg[:, :-1], bg[1:, :] - bg[:-1, :]
        tvc = (
            torch.sqrt(cdx1[:-1, :] * cdx1[:-1, :] + cdy1[:, :-1] * cdy1[:, :-1] + eps_c).mean()
            + torch.sqrt(cdx2[:-1, :] * cdx2[:-1, :] + cdy2[:, :-1] * cdy2[:, :-1] + eps_c).mean()
        )
        return tvl, tvc

    def data_loss_batch(pred: torch.Tensor, loc_idx: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        gi = acc_global_t[loc_idx if on_gpu_all else loc_idx.cpu()]
        tgt = y_norm[gi].to(device)
        diff = pred - tgt
        # Pseudo-Huber loss: == diff^2 for small noise, linear for hot pixels / flicker / moving objects!
        ph = 2.0 * huber_d2 * (torch.sqrt(1.0 + diff * diff * inv_huber_d2) - 1.0)
        w_pix = fw_t[loc_idx, None, None] * valid_mask
        if hdr_mode:
            pre_b = pre_all[gi].to(device)
            sat_w = torch.where(pre_b >= 0.95, torch.zeros_like(pre_b), torch.ones_like(pre_b))
            sat_w = torch.where(pre_b <= 0.015, sat_w * 0.20, sat_w)
            # True read+shot noise inverse-variance weight: g^2 / (read_floor + g * y)
            # cleanly down-weights noisy 5-bit -2EV shadows while keeping 0EV/(-2EV) takeover on highlights!
            g_b = torch.clamp(gain_t[gi].to(device), 0.15, 4.0)[:, None, None]
            iv_w = (g_b * g_b) / (0.04 * sig_ratio + g_b * torch.clamp(tgt, 0.01, 1.0))
            w_pix = w_pix * sat_w * iv_w
        return (ph * w_pix).sum() / torch.clamp(w_pix.sum(), min=1.0)

    # Warmup (2 epochs, PSF frozen at sig_init) so x sharpens before PSF starts moving — avoids undershoot!
    t_solve_start = time.perf_counter()
    n_calib = min(accepted, 512)
    with torch.no_grad():
        kw_init = torch.exp(-(k_coords * k_coords) / (2.0 * sig_init * sig_init))
        kw_init = kw_init / kw_init.sum(dim=1, keepdim=True)
        kx_init = kw_init.view(1, 1, 1, ks).expand(3, 1, 1, ks).contiguous()
        ky_init = kw_init.view(1, 1, ks, 1).expand(3, 1, ks, 1).contiguous()
    opt_w = torch.optim.Adam([x], lr=lr_w)
    for ep in range(2):
        sub_perm = torch.randperm(accepted, device=device)[:n_calib]
        for s0 in range(0, n_calib, bs_solve):
            bi = sub_perm[s0 : s0 + bs_solve]
            opt_w.zero_grad(set_to_none=True)
            xb = F.conv2d(F.pad(x, (r_k, r_k, 0, 0), mode="replicate"), kx_init, groups=3)
            xb = F.conv2d(F.pad(xb, (0, 0, r_k, r_k), mode="replicate"), ky_init, groups=3)
            grid, vmask = get_grid_and_valid_batch(bi)
            pred3 = F.grid_sample(xb.expand(len(bi), 3, hw_hr, ww_hr), grid, mode="bilinear", padding_mode="border", align_corners=True)
            pred = (pred3 * masks_3[None]).sum(dim=1)
            dl = data_loss_batch(pred, bi, vmask)
            tvl, tvc = charbonnier_tv_terms(x)
            (dl + tv_lum_w * tvl + tv_chr_w * tvc).backward()
            opt_w.step()
            with torch.no_grad():
                x.clamp_(0.0, x_max)

    # Phase A: Jointly calibrate real lens per-channel anisotropic PSF (now that x has sharp edges!)
    calib_epochs = 5 if accepted >= 256 else 6
    emit("DECONVOLVING", accepted, rej_blur, rej_align, f"MFSR calibrating R/G/B PSF ({s1_scale}× Raw-Bayer)", 0.38, avg_shift, avg_rot)
    opt_a = torch.optim.Adam([
        {"params": [x], "lr": lr_a},
        {"params": [sig_xy], "lr": 0.14},
    ])
    for ep in range(calib_epochs):
        sub_perm = torch.randperm(accepted, device=device)[:n_calib]
        for s0 in range(0, n_calib, bs_solve):
            bi = sub_perm[s0 : s0 + bs_solve]
            opt_a.zero_grad(set_to_none=True)
            sc_ = sig_xy.clamp(sig_min, sig_max)
            kx = torch.exp(-(k_coords * k_coords) / (2.0 * sc_[:, 0:1] ** 2))
            kx = kx / kx.sum(dim=1, keepdim=True)
            ky = torch.exp(-(k_coords * k_coords) / (2.0 * sc_[:, 1:2] ** 2))
            ky = ky / ky.sum(dim=1, keepdim=True)
            xb = F.conv2d(F.pad(x, (r_k, r_k, 0, 0), mode="replicate"), kx.view(3, 1, 1, ks), groups=3)
            xb = F.conv2d(F.pad(xb, (0, 0, r_k, r_k), mode="replicate"), ky.view(3, 1, ks, 1), groups=3)
            grid, vmask = get_grid_and_valid_batch(bi)
            pred3 = F.grid_sample(xb.expand(len(bi), 3, hw_hr, ww_hr), grid, mode="bilinear", padding_mode="border", align_corners=True)
            pred = (pred3 * masks_3[None]).sum(dim=1)
            dl = data_loss_batch(pred, bi, vmask)
            tvl, tvc = charbonnier_tv_terms(x)
            psf_prior = 1e-6 * (((sc_ - sig_init) / sig_init) ** 2).mean()
            (dl + tv_lum_w * tvl + tv_chr_w * tvc + psf_prior).backward()
            opt_a.step()
            with torch.no_grad():
                x.clamp_(0.0, x_max)
                sig_xy.clamp_(sig_min, sig_max)
        emit(
            "DECONVOLVING", accepted, rej_blur, rej_align,
            f"MFSR PSF cal {ep + 1}/{calib_epochs} · R={float(sig_xy[0].detach().mean()):.2f} G={float(sig_xy[1].detach().mean()):.2f} B={float(sig_xy[2].detach().mean()):.2f}",
            0.38 + 0.16 * ((ep + 1) / calib_epochs),
            avg_shift, avg_rot,
        )

    # Freeze learned separable kernels for ultra-fast Phase B reconstruction!
    with torch.no_grad():
        sc_final = sig_xy.detach().clamp(sig_min, sig_max)
        kx_f = torch.exp(-(k_coords * k_coords) / (2.0 * sc_final[:, 0:1] ** 2))
        kx_f = (kx_f / kx_f.sum(dim=1, keepdim=True)).view(3, 1, 1, ks).contiguous()
        ky_f = torch.exp(-(k_coords * k_coords) / (2.0 * sc_final[:, 1:2] ** 2))
        ky_f = (ky_f / ky_f.sum(dim=1, keepdim=True)).view(3, 1, ks, 1).contiguous()
        psf_np = np.round(sc_final.cpu().numpy(), 3)

    # Phase B: Full-burst frozen-PSF Adam + CosineAnnealingLR solving with joint raw-Bayer
    # residual pose (dx, dy, rot, scale) and per-frame AE gain refinement!
    # Keep ONLY `x` inside Adam; update per-frame pose/gain strictly for active indices `bi`
    # so Adam never ghost-steps absent frames across mini-batches (fixes 528x528 swirl drift!).
    solve_epochs = 12 if accepted >= 256 else 16
    roi_radius = max(64.0, 0.5 * math.hypot(win_w, win_h))
    rad_scale = 100.0 / roi_radius
    opt_b = torch.optim.Adam([x], lr=lr_b)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=solve_epochs, eta_min=lr_min)
    for ep in range(solve_epochs):
        freeze_geo = ep < 1
        ep_decay = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, solve_epochs)))
        perm = torch.randperm(accepted, device=device)
        for s0 in range(0, accepted, bs_solve):
            bi = perm[s0 : s0 + bs_solve]
            opt_b.zero_grad(set_to_none=True)
            for p_r in (ddx_r, ddy_r, dth_r, dscl_r, dgain_r):
                p_r.grad = None
            xb = F.conv2d(F.pad(x, (r_k, r_k, 0, 0), mode="replicate"), kx_f, groups=3)
            xb = F.conv2d(F.pad(xb, (0, 0, r_k, r_k), mode="replicate"), ky_f, groups=3)
            grid, vmask = get_grid_and_valid_batch(
                bi,
                dx_off=ddx_r[bi],
                dy_off=ddy_r[bi],
                th_off=dth_r[bi],
                scl_off=dscl_r[bi],
            )
            pred3 = F.grid_sample(xb.expand(len(bi), 3, hw_hr, ww_hr), grid, mode="bilinear", padding_mode="border", align_corners=True)
            pred = (pred3 * masks_3[None]).sum(dim=1)
            pred = pred * (1.0 + dgain_r[bi])[:, None, None]
            dl = data_loss_batch(pred, bi, vmask)
            tvl, tvc = charbonnier_tv_terms(x)
            reg_g = 2e-5 * ((dgain_r[bi] ** 2).mean() + (dscl_r[bi] ** 2).mean()) + 2e-4 * (dth_r[bi] ** 2).mean()
            (dl + tv_lum_w * tvl + tv_chr_w * tvc + reg_g).backward()
            opt_b.step()
            with torch.no_grad():
                x.clamp_(0.0, x_max)
                if dgain_r.grad is not None:
                    dg = dgain_r.grad[bi]
                    dgain_r[bi] = (dgain_r[bi] - (0.005 * ep_decay) * torch.tanh(dg * 200.0)).clamp(-0.06, 0.06)
                if not freeze_geo and ddx_r.grad is not None:
                    ddx_r[bi] = (ddx_r[bi] - (0.015 * ep_decay) * torch.tanh(ddx_r.grad[bi] * 2e4)).clamp(-0.6, 0.6)
                    ddy_r[bi] = (ddy_r[bi] - (0.015 * ep_decay) * torch.tanh(ddy_r.grad[bi] * 2e4)).clamp(-0.6, 0.6)
                    dth_r[bi] = (dth_r[bi] - (0.00025 * rad_scale * ep_decay) * torch.tanh(dth_r.grad[bi] * 1e3)).clamp(-0.0028, 0.0028)
                    dscl_r[bi] = (dscl_r[bi] - (0.00020 * rad_scale * ep_decay) * torch.tanh(dscl_r.grad[bi] * 1e3)).clamp(-0.0035, 0.0035)
        sched_b.step()
        emit(
            "DECONVOLVING", accepted, rej_blur, rej_align,
            f"MFSR Raw-Bayer {s1_scale}× epoch {ep + 1}/{solve_epochs}",
            0.50 + 0.38 * ((ep + 1) / solve_epochs),
            avg_shift, avg_rot,
        )

    with torch.no_grad():
        res_ddx_std = float(ddx_r.detach().std().item()) if accepted > 1 else 0.0
        res_ddy_std = float(ddy_r.detach().std().item()) if accepted > 1 else 0.0
        res_dth_deg = float(dth_r.detach().std().item() * (180.0 / math.pi)) if accepted > 1 else 0.0
        res_dscl_pct = float(dscl_r.detach().std().item() * 100.0) if accepted > 1 else 0.0
        res_dgain_pct = float(dgain_r.detach().std().item() * 100.0) if accepted > 1 else 0.0
        dx_acc = dx_acc + ddx_r.detach()
        dy_acc = dy_acc + ddy_r.detach()
        th_acc = th_acc + dth_r.detach()

    t_solve = time.perf_counter() - t_solve_start

    # Post-reconstruction sensor-linear -> camera sRGB-linear (highlight neutralization + 3x3 CCM strictly AFTER MFSR!)
    def finalize_rgb_sensor_to_linear(img_chw: torch.Tensor) -> np.ndarray:
        rgb = img_chw.permute(1, 2, 0).cpu().numpy().astype(np.float32)
        if not hdr_mode:
            rv, gv, bv = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
            white_clip = (gv >= 0.94) & (rv >= 0.88) & (bv >= 0.88)
            if np.any(white_clip):
                peak = np.minimum(1.0, np.maximum(rv, np.maximum(gv, bv)))
                t = np.clip((gv - 0.94) / 0.06, 0.0, 1.0)
                for c in range(3):
                    rgb[:, :, c] = np.where(white_clip, rgb[:, :, c] + (peak - rgb[:, :, c]) * t, rgb[:, :, c])
        if ccm is not None:
            rgb = np.maximum(0.0, rgb @ ccm.T)
        return rgb.astype(np.float32)

    # Crop halo padding back to exact target ROI before CCM + Lanczos-4 zoom!
    x_roi = x.detach()[0, :, halo * s1_scale : (halo + target_h) * s1_scale, halo * s1_scale : (halo + target_w) * s1_scale] if halo > 0 else x.detach()[0]
    stage1_np = finalize_rgb_sensor_to_linear(x_roi)
    if stage1_np.shape[1] != s1_w or stage1_np.shape[0] != s1_h:
        stage1_np = np.maximum(0.0, cv2.resize(stage1_np, (s1_w, s1_h), interpolation=cv2.INTER_AREA))
    ref_roi_s = ref_rgb_s.detach()[:, roi_y0 : roi_y0 + target_h, roi_x0 : roi_x0 + target_w] if has_overscan else ref_rgb_s.detach()
    ref_lin_np = finalize_rgb_sensor_to_linear(ref_roi_s)

    # Optional tiny lateral CA check strictly after MFSR (applied only if genuine >= 0.25px shift exists!)
    emit("CA_ALIGN", accepted, rej_blur, rej_align, "Checking post-solve residual CA", 0.90, avg_shift, avg_rot)
    s1_t = torch.from_numpy(stage1_np).to(device)
    ca_applied = False
    ca_info = {"rDx": 0.0, "rDy": 0.0, "bDx": 0.0, "bDy": 0.0}
    s1_ca, ca_applied_raw, ca_info = _lateral_ca_correct_gpu(s1_t)
    if ca_applied_raw and (math.hypot(ca_info["rDx"], ca_info["rDy"]) >= 0.30 or math.hypot(ca_info["bDx"], ca_info["bDy"]) >= 0.30):
        stage1_np = s1_ca.cpu().numpy().astype(np.float32)
        ca_applied = True

    emit("ZOOMING", accepted, rej_blur, rej_align, f"Lanczos zoom → {plan['final_w']}×{plan['final_h']}", 0.94, avg_shift, avg_rot)
    final_lin = _lanczos3_resample_np(stage1_np, plan["final_w"], plan["final_h"])
    stage2_scale = plan["final_w"] / max(1.0, float(s1_w))
    # MFSR already inverted the optical PSF — skip heavy sharpening to preserve zero ringing!
    mfsr_sharp = min(0.10, sharpen_amt * 0.25) if plan["final_w"] > s1_w else 0.0
    sharp_sigma = float(np.clip(0.95 * stage2_scale, 1.1, 2.5)) if plan["final_w"] > s1_w else 0.95
    if mfsr_sharp > 0.01:
        final_lin = _unsharp_mask_gpu(torch.from_numpy(final_lin).to(device), mfsr_sharp, sharp_sigma).cpu().numpy().astype(np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = int((time.perf_counter() - t0) * 1000)
    eff_zoom = max(plan["final_w"] / max(1.0, target_w), plan["final_h"] / max(1.0, target_h))
    g_sig_mean = float(psf_np[1].mean())

    emit("FINISHING", accepted, rej_blur, rej_align, "Encoding HDR base & saving outputs", 0.98, avg_shift, avg_rot)

    # Compact per-frame diagnostics
    per_frame_diag: list[dict[str, Any]] = []
    acc_dx_np = dx_acc.cpu().numpy()
    acc_dy_np = dy_acc.cpu().numpy()
    acc_th_np = th_acc.cpu().numpy() * (180.0 / math.pi)
    acc_ncc_np = ncc_acc.cpu().numpy()
    for k in range(accepted):
        gi = int(acc_global_np[k])
        per_frame_diag.append({
            "idx": gi,
            "status": "ok",
            "dx": float(acc_dx_np[k]),
            "dy": float(acc_dy_np[k]),
            "rot": float(acc_th_np[k]),
            "ncc": float(acc_ncc_np[k]),
            "score": float(scores[gi]),
            "gainNorm": float(gain_norm[gi]),
        })
    for gi in rej_blur_idx[:128]:
        per_frame_diag.append({"idx": int(gi), "status": "rej_blur", "score": float(scores[gi])})
    rej_global_np = cand_idx[rej_pos.cpu().numpy()]
    for gi in rej_global_np[:128]:
        per_frame_diag.append({"idx": int(gi), "status": "rej_align", "score": float(scores[gi])})

    stats = {
        "inputWidth": target_w,
        "inputHeight": target_h,
        "stage1Width": s1_w,
        "stage1Height": s1_h,
        "stage1Scale": s1_scale,
        "outputWidth": plan["final_w"],
        "outputHeight": plan["final_h"],
        "requestedLinearZoom": target_zoom,
        "effectiveLinearZoom": eff_zoom,
        "wasCapped": bool(plan["was_capped"]),
        "framesCaptured": n_frames,
        "framesTarget": int(config.get("targetFrames", n_frames)),
        "framesAccepted": accepted,
        "framesRejectedBlur": rej_blur,
        "framesRejectedAlign": rej_align,
        "stoppedEarly": bool(config.get("stoppedEarly", False)),
        "avgShiftPx": avg_shift,
        "avgSubPixelShiftPx": avg_shift % 1.0,
        "avgAbsRotationDeg": avg_rot,
        "bayerDrizzleUsed": True,
        "hdrBracketingUsed": hdr_mode,
        "deconvolutionIterations": calib_epochs + solve_epochs,
        "processingTimeMs": total_ms,
        "formatLabel": "PC-MFSR",
        "stackMode": mode,
        "trueRawBayerUsed": True,
        "caCorrected": ca_applied,
        "estimatedPsfSigma": g_sig_mean,
        "avgLocalTilePx": 0.0,
    }

    return {
        "stats": stats,
        "stage1_lin": stage1_np,
        "final_lin": final_lin,
        "ref_lin": ref_lin_np,
        "sharpeningStrength": mfsr_sharp,
        "sharpeningSigma": sharp_sigma,
        "diagnostics": {
            "solver": "RAW_BAYER_MFSR",
            "captureSize": [w, h],
            "targetRoiSize": [target_w, target_h],
            "overscanHaloPx": halo,
            "isHandheldDrift": is_handheld_drift,
            "device": str(device),
            "alignSec": round(t_align, 3),
            "solveSec": round(t_solve, 3),
            "totalSec": round(total_ms / 1000.0, 3),
            "refIdx": ref_idx,
            "refSharpness": ref_sharp,
            "medianSharpness": med_score,
            "thresholdUsed": float(strict_thr if accepted > n_frames // 4 else relaxed_thr),
            "learnedPsfSigXY": {"R": psf_np[0].tolist(), "G": psf_np[1].tolist(), "B": psf_np[2].tolist()},
            "residualPoseStd": {
                "ddxPx": round(res_ddx_std, 4),
                "ddyPx": round(res_ddy_std, 4),
                "dthDeg": round(res_dth_deg, 4),
                "dsclPct": round(res_dscl_pct, 4),
                "dgainPct": round(res_dgain_pct, 4),
            },
            "tvWeights": {"lum": round(tv_lum_w, 6), "chr": round(tv_chr_w, 6), "huberDelta": round(huber_delta, 5)},
            "gainNormRange": [round(float(gain_norm.min()), 4), round(float(gain_norm.max()), 4)],
            "caShift": ca_info,
            "frames": per_frame_diag,
        },
    }


def stack_burst_gpu(
    frames_rgb: list[np.ndarray],
    cfas: list[int],
    exp_scales: list[float],
    config: dict[str, Any],
    device: torch.device,
    on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_frames = len(frames_rgb)
    if n_frames == 0:
        raise ValueError("No frames to stack")

    mode = config.get("mode", "PRECISION")
    is_precision = mode == "PRECISION"
    target_zoom = int(config.get("targetZoom", 32))
    deconv_iters = int(config.get("deconvIters", 6 if is_precision else 4))
    sharpen_amt = float(config.get("sharpening", 0.35))
    hdr_mode = bool(config.get("hdrBracketing", False))
    h, w, _ = frames_rgb[0].shape

    def emit(phase: str, acc: int, rej_b: int, rej_a: int, detail: str, frac: float, avg_shift: float = 0.0, avg_rot: float = 0.0):
        if on_progress:
            elapsed = max(0.05, time.perf_counter() - t0)
            on_progress({
                "phase": phase,
                "captured": n_frames,
                "target": int(config.get("targetFrames", n_frames)),
                "accepted": acc,
                "rejectedBlur": rej_b,
                "rejectedAlign": rej_a,
                "detail": detail,
                "progress": float(max(0.0, min(1.0, frac))),
                "fps": float(n_frames / elapsed),
                "avgShiftPx": float(avg_shift),
                "avgRotDeg": float(avg_rot),
            })

    emit("WARMUP", 0, 0, 0, f"Scoring all {n_frames} frames on {device}", 0.15)

    # 1) Global sharpness scoring across ALL frames (huge PC upgrade over first-16 warm-up!)
    gray_batch_cpu = np.stack(
        [0.2126 * f[:, :, 0] + 0.7152 * f[:, :, 1] + 0.0722 * f[:, :, 2] for f in frames_rgb],
        axis=0,
    ).astype(np.float32)

    scores = np.empty(n_frames, dtype=np.float64)
    chunk = 64
    for i in range(0, n_frames, chunk):
        g_t = torch.from_numpy(gray_batch_cpu[i : i + chunk]).to(device)
        scores[i : i + chunk] = _sharpness_scores_gpu(g_t).cpu().numpy()

    if hdr_mode:
        order = sorted(
            range(n_frames),
            key=lambda i: (abs(math.log(max(0.0625, min(16.0, exp_scales[i])))) > 0.35, -scores[i]),
        )
    else:
        order = list(np.argsort(-scores))

    ref_idx = int(order[0])
    ref_sharp = max(float(scores[ref_idx]), 1e-12)
    ref_rgb = frames_rgb[ref_idx]
    ref_gray = gray_batch_cpu[ref_idx]
    ref_lum85 = float(np.percentile(ref_gray[:: max(1, h // 64), :: max(1, w // 64)], 85)) if hdr_mode else 0.0

    # Adaptive lucky cutoff anchored to GLOBAL median across the full burst!
    med_score = float(np.median(scores))
    relaxed_thr = med_score * (0.35 if hdr_mode else 0.65)
    strict_thr = med_score * 0.85 if (is_precision and not hdr_mode and n_frames >= 256) else relaxed_thr

    min_peak = 0.005 if hdr_mode else 0.008
    min_psr = 4.8 if hdr_mode else 6.5
    min_ncc = 0.10 if hdr_mode else 0.18
    max_shift_px = min(w, h) * 0.35

    # Precompute reference FFT on GPU
    fft_h = 1 << math.ceil(math.log2(max(32, h)))
    fft_w = 1 << math.ceil(math.log2(max(32, w)))
    wx = torch.hann_window(w, periodic=False, device=device, dtype=torch.float32)
    wy = torch.hann_window(h, periodic=False, device=device, dtype=torch.float32)
    hann = wy.unsqueeze(1) * wx.unsqueeze(0)

    ref_s = _binomial_smooth_gpu(torch.from_numpy(ref_gray).to(device).unsqueeze(0).unsqueeze(0), passes=2)[0, 0]
    ref_win = (ref_s - ref_s.mean()) * hann
    ref_pad = torch.zeros((fft_h, fft_w), device=device, dtype=torch.float32)
    ref_pad[:h, :w] = ref_win
    ref_fft_conj = torch.conj(torch.fft.rfft2(ref_pad))

    # Plan Stage 1 + Stage 2
    plan = plan_two_stage(w, h, target_zoom, n_frames)
    s1_scale = plan["stage1_scale"]
    s1_w = plan["stage1_out_w"]
    s1_h = plan["stage1_out_h"]
    sigma_out = drizzle_sigma_for(s1_scale, n_frames)
    if is_precision and n_frames >= 512 and s1_scale >= 6:
        # With 512-1024 real dithered frames filling all 64 sub-pixels, tighter drop unlocks sharp optical detail!
        sigma_out = min(sigma_out, 0.80)
    can_bayer = cfas[ref_idx] in (0, 1, 2, 3) and plan["stage1_in_w"] == w and plan["stage1_in_h"] == h
    interp_w = (0.0 if n_frames >= 256 else 0.12) if (is_precision and can_bayer) else 0.42

    # Persistent GPU Drizzle accumulators (exact float32, unclamped HDR!)
    acc_rgb = torch.zeros((s1_h, s1_w, 3), device=device, dtype=torch.float32)
    acc_w = torch.zeros((s1_h, s1_w, 3 if can_bayer else 1), device=device, dtype=torch.float32)

    rad = 2 if sigma_out <= 0.96 else min(5, math.ceil(2.0 * sigma_out))
    inv_2s2 = 1.0 / (2.0 * sigma_out * sigma_out)
    half_shift = 0.5 * s1_scale - 0.5
    bayer_w_cache: dict[int, torch.Tensor] = {}

    def get_bayer_w(cfa_val: int) -> torch.Tensor:
        if cfa_val not in bayer_w_cache:
            bayer_w_cache[cfa_val] = _bayer_weights_tensor(cfa_val, h, w, interp_w, device)
        return bayer_w_cache[cfa_val]

    # Precompute integer offset stencil for fast vectorized GPU Drizzle splatting!
    yy_in, xx_in = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    offs = torch.arange(-rad, rad + 1, device=device, dtype=torch.long)
    oy_off, ox_off = torch.meshgrid(offs, offs, indexing="ij")
    oy_off_list = [int(v) for v in oy_off.flatten().tolist()]
    ox_off_list = [int(v) for v in ox_off.flatten().tolist()]
    n_taps = len(oy_off_list)

    ref_s_t = torch.from_numpy(ref_gray).to(device)
    ref_4d_t = ref_s_t.unsqueeze(0).unsqueeze(0)
    rob_cutoff = float(np.clip(float(ref_s_t.max().item()) * 0.38, 0.06, 0.45))

    def splat_frame_gpu(
        rgb_t: torch.Tensor,
        dx: float,
        dy: float,
        angle_deg: float,
        frame_weight: float,
        cfa_val: int,
        exp_scale: float,
        ncc_val: float = 1.0,
    ) -> None:
        # Forward warp input pixels (x, y) into reference coordinates (rx, ry)
        if abs(angle_deg) < 1e-4:
            rx = xx_in - dx
            ry = yy_in - dy
        else:
            ang = math.radians(angle_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            piv_x, piv_y = w * 0.5, h * 0.5
            ux = xx_in - piv_x
            uy = yy_in - piv_y
            rx = piv_x + ux * ca + uy * sa - dx
            ry = piv_y - ux * sa + uy * ca - dy

        # Optional per-pixel HDR + BILINEAR Tukey biweight robustness weighting
        # (bilinear sampling eliminates ragged stipple borders on crisp sub-pixel shifted edges!).
        sw = torch.full((h, w), frame_weight, device=device, dtype=torch.float32)
        if hdr_mode:
            inv_e = 1.0 / max(exp_scale, 1e-6)
            raw_peak = rgb_t.max(dim=2).values * inv_e
            d = (raw_peak - 0.5) * 2.0
            d2 = d * d
            hw = torch.clamp(1.0 - 0.55 * d2 * d2, min=0.10)
            hw = torch.where(raw_peak >= 0.96, torch.full_like(hw, 0.03), hw)
            hw = torch.where(raw_peak <= 0.015, torch.full_like(hw, 0.25), hw)
            sw = sw * hw
        elif is_precision and frame_weight < 0.999 and ncc_val < 0.97:
            nx = (rx / max(1.0, w - 1.0)) * 2.0 - 1.0
            ny = (ry / max(1.0, h - 1.0)) * 2.0 - 1.0
            grid = torch.stack([nx, ny], dim=-1).unsqueeze(0)
            ref_bilin = F.grid_sample(ref_4d_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0]
            lum = 0.2126 * rgb_t[:, :, 0] + 0.7152 * rgb_t[:, :, 1] + 0.0722 * rgb_t[:, :, 2]
            u = torch.abs(lum - ref_bilin) / rob_cutoff
            tw = torch.where(u >= 1.0, torch.zeros_like(u), (1.0 - u * u) ** 2)
            sw = sw * tw

        ox_f = rx * s1_scale + half_shift
        oy_f = ry * s1_scale + half_shift
        ix_c = ox_f.round().long()
        iy_c = oy_f.round().long()
        frac_x = ox_f - ix_c.float()
        frac_y = oy_f - iy_c.float()

        acc_rgb_flat = acc_rgb.view(-1, 3)
        acc_w_flat = acc_w.view(-1, 3 if can_bayer else 1)

        if can_bayer and cfa_val in (0, 1, 2, 3):
            bw = get_bayer_w(cfa_val) * sw.unsqueeze(2)
            bw_flat = bw.view(-1, 3)
            rgb_flat = rgb_t.view(-1, 3)
            for t in range(n_taps):
                ox_t = ox_off_list[t]
                oy_t = oy_off_list[t]
                tx = ix_c + ox_t
                ty = iy_c + oy_t
                valid = (tx >= 0) & (tx < s1_w) & (ty >= 0) & (ty < s1_h)
                ddx = float(ox_t) - frac_x
                ddy = float(oy_t) - frac_y
                kw = torch.exp(-(ddx * ddx + ddy * ddy) * inv_2s2) * valid.float()
                idx_1d = torch.clamp(ty, 0, s1_h - 1) * s1_w + torch.clamp(tx, 0, s1_w - 1)
                idx_flat = idx_1d.view(-1)
                w_k = bw_flat * kw.view(-1, 1)
                acc_rgb_flat.index_add_(0, idx_flat, rgb_flat * w_k)
                acc_w_flat.index_add_(0, idx_flat, w_k)
        else:
            sw_flat = sw.view(-1, 1)
            rgb_flat = rgb_t.view(-1, 3)
            for t in range(n_taps):
                ox_t = ox_off_list[t]
                oy_t = oy_off_list[t]
                tx = ix_c + ox_t
                ty = iy_c + oy_t
                valid = (tx >= 0) & (tx < s1_w) & (ty >= 0) & (ty < s1_h)
                ddx = float(ox_t) - frac_x
                ddy = float(oy_t) - frac_y
                kw = torch.exp(-(ddx * ddx + ddy * ddy) * inv_2s2) * valid.float()
                idx_1d = torch.clamp(ty, 0, s1_h - 1) * s1_w + torch.clamp(tx, 0, s1_w - 1)
                idx_flat = idx_1d.view(-1)
                w_k = sw_flat * kw.view(-1, 1)
                acc_rgb_flat.index_add_(0, idx_flat, rgb_flat * w_k)
                acc_w_flat.index_add_(0, idx_flat, w_k)

    # Accumulate reference F0
    t_align_start = time.perf_counter()
    ref_rgb_t = torch.from_numpy(ref_rgb).to(device)
    splat_frame_gpu(ref_rgb_t, 0.0, 0.0, 0.0, 1.0, cfas[ref_idx], exp_scales[ref_idx])

    accepted = 1
    rej_blur = 0
    rej_align = 0
    shift_sum = 0.0
    rot_sum = 0.0
    thr = strict_thr
    per_frame_diag: list[dict[str, Any]] = []

    for rank, idx in enumerate(order[1:], start=1):
        sc = float(scores[idx])
        if sc < thr:
            if thr > relaxed_thr and rank >= 64 and accepted * 4 < rank:
                thr = relaxed_thr
            else:
                rej_blur += 1
                per_frame_diag.append({"idx": int(idx), "status": "rej_blur", "score": sc})
                continue

        f_rgb = frames_rgb[idx]
        f_gray = gray_batch_cpu[idx]
        exp_s = exp_scales[idx]
        if hdr_mode and ref_lum85 > 0.01 and abs(exp_s - 1.0) <= 0.02:
            cur85 = float(np.percentile(f_gray[:: max(1, h // 64), :: max(1, w // 64)], 85))
            if cur85 > 0.01:
                ratio = ref_lum85 / cur85
                if ratio > 1.75 or ratio < 0.57:
                    exp_s = float(np.clip(ratio, 0.125, 8.0))
                    f_rgb = f_rgb * exp_s
                    f_gray = f_gray * exp_s

        tgt_s = _binomial_smooth_gpu(torch.from_numpy(f_gray).to(device).unsqueeze(0).unsqueeze(0), passes=2)[0, 0]
        dx, dy, peak, psr = _phase_correlate_shift_gpu(ref_fft_conj, hann, tgt_s, max_shift_px, fft_h, fft_w)

        angle_deg = 0.0
        ncc = 1.0
        reason = None
        if peak < min_peak:
            reason = "peak"
        elif psr < min_psr:
            reason = "psr"
        elif math.hypot(dx, dy) > max_shift_px:
            reason = "shift"
        else:
            dx, dy, angle_deg, ncc = _refine_rotation_gpu(ref_s, tgt_s, dx, dy, max_deg=2.5)
            if ncc < min_ncc:
                reason = "ncc"

        if reason is not None:
            # Zero-shift fallback on tripod/stand bursts
            z_ncc = _ncc_gpu(ref_s, tgt_s)
            if z_ncc >= 0.45:
                dx, dy, angle_deg, ncc, reason = 0.0, 0.0, 0.0, z_ncc, None
            else:
                rej_align += 1
                per_frame_diag.append({"idx": int(idx), "status": f"rej_{reason}", "peak": peak, "psr": psr, "ncc": ncc, "dx": dx, "dy": dy})
                continue

        rel = max(0.05, min(1.0, sc / ref_sharp))
        fw = max(0.35, rel) if hdr_mode else (rel ** 3 if is_precision else rel ** 2)
        rgb_t = torch.from_numpy(f_rgb).to(device)
        splat_frame_gpu(rgb_t, dx, dy, angle_deg, fw, cfas[idx], exp_s, ncc_val=ncc)
        accepted += 1
        shift_sum += math.hypot(dx, dy)
        rot_sum += abs(angle_deg)
        per_frame_diag.append({"idx": int(idx), "status": "ok", "dx": dx, "dy": dy, "rot": angle_deg, "peak": peak, "psr": psr, "ncc": ncc, "score": sc})

        if rank % 16 == 0 or rank == n_frames - 1:
            non_ref = max(1, accepted - 1)
            emit(
                "STREAMING",
                accepted,
                rej_blur,
                rej_align,
                f"GPU Drizzle {rank + 1}/{n_frames} · {accepted} stacked",
                0.20 + 0.58 * (rank / max(1, n_frames - 1)),
                shift_sum / non_ref,
                rot_sum / non_ref,
            )

    t_align = time.perf_counter() - t_align_start

    # Normalize accumulated float32 Stage-1 image (fill sparse pixels from F0 bilinear)
    ref_fb = F.interpolate(
        ref_rgb_t.permute(2, 0, 1).unsqueeze(0), size=(s1_h, s1_w), mode="bilinear", align_corners=False
    ).squeeze(0).permute(1, 2, 0)
    if can_bayer:
        valid_mask = acc_w > 1e-5
        stage1 = torch.where(valid_mask, acc_rgb / torch.clamp(acc_w, min=1e-5), ref_fb)
    else:
        valid_mask = acc_w > 1e-5
        stage1 = torch.where(valid_mask, acc_rgb / torch.clamp(acc_w, min=1e-5), ref_fb)
    stage1 = torch.clamp(stage1, min=0.0)

    # Save raw Stage-1 (pre-CA/RL) check stats
    ca_applied = False
    ca_info = {"rDx": 0.0, "rDy": 0.0, "bDx": 0.0, "bDy": 0.0}
    eff_sigma = float(config.get("deconvSigma", 0.85))
    tv_lambda = 0.0

    if is_precision:
        emit("CA_ALIGN", accepted, rej_blur, rej_align, "GPU Lateral CA & PSF estimation", 0.82)
        stage1, ca_applied, ca_info = _lateral_ca_correct_gpu(stage1)
        eff_sigma = _estimate_psf_sigma(stage1.cpu().numpy(), s1_scale, is_precision=True)
        tv_lambda = 0.008
        # High-SNR bursts (256+ real frames on GPU) cleanly tolerate deeper RL deconvolution!
        if accepted >= 512 and deconv_iters in (4, 6):
            deconv_iters = 16
        elif accepted >= 256 and deconv_iters == 6:
            deconv_iters = 10

    emit("DECONVOLVING", accepted, rej_blur, rej_align, f"GPU RL Deconv {s1_w}×{s1_h} (σ={eff_sigma:.2f}, {deconv_iters} iters)", 0.88)
    stage1 = _richardson_lucy_gpu(stage1, deconv_iters, eff_sigma, tv_lambda)

    stage1_np = stage1.cpu().numpy().astype(np.float32)

    # Honor overscanned targetCropWidth/Height in fallback Drizzle+RL path too!
    raw_tw = int(config.get("targetCropWidth", w))
    raw_th = int(config.get("targetCropHeight", h))
    rot_deg = int(config.get("rotationDegrees", 0))
    if rot_deg % 180 == 90:
        tw_fb, th_fb = min(w, raw_th), min(h, raw_tw)
    else:
        tw_fb, th_fb = min(w, raw_tw), min(h, raw_th)
    ref_out = ref_rgb.astype(np.float32)
    if tw_fb < w or th_fb < h:
        rx0, ry0 = (w - tw_fb) // 2, (h - th_fb) // 2
        ref_out = ref_out[ry0 : ry0 + th_fb, rx0 : rx0 + tw_fb]
        s1x0, s1y0 = rx0 * s1_scale, ry0 * s1_scale
        stage1_np = stage1_np[s1y0 : s1y0 + th_fb * s1_scale, s1x0 : s1x0 + tw_fb * s1_scale]
        plan = plan_two_stage(tw_fb, th_fb, target_zoom, accepted)
        s1_w, s1_h = stage1_np.shape[1], stage1_np.shape[0]
        w_stat, h_stat = tw_fb, th_fb
    else:
        w_stat, h_stat = w, h

    emit("ZOOMING", accepted, rej_blur, rej_align, f"Lanczos zoom → {plan['final_w']}×{plan['final_h']}", 0.94)
    final_lin = _lanczos3_resample_np(stage1_np, plan["final_w"], plan["final_h"])
    stage2_scale = plan["final_w"] / max(1.0, float(s1_w))
    sharp_sigma = float(np.clip(0.95 * stage2_scale, 1.1, 3.0)) if plan["final_w"] > s1_w else 0.95
    if sharpen_amt > 0.01:
        final_t = _unsharp_mask_gpu(torch.from_numpy(final_lin).to(device), sharpen_amt, sharp_sigma)
        final_lin = final_t.cpu().numpy().astype(np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_ms = int((time.perf_counter() - t0) * 1000)
    non_ref = max(1, accepted - 1)
    avg_shift = shift_sum / non_ref if accepted > 1 else 0.0
    avg_rot = rot_sum / non_ref if accepted > 1 else 0.0
    eff_zoom = max(plan["final_w"] / max(1.0, w_stat), plan["final_h"] / max(1.0, h_stat))

    emit("FINISHING", accepted, rej_blur, rej_align, "Encoding HDR base & saving outputs", 0.98, avg_shift, avg_rot)

    stats = {
        "inputWidth": w_stat,
        "inputHeight": h_stat,
        "stage1Width": s1_w,
        "stage1Height": s1_h,
        "stage1Scale": s1_scale,
        "outputWidth": plan["final_w"],
        "outputHeight": plan["final_h"],
        "requestedLinearZoom": target_zoom,
        "effectiveLinearZoom": eff_zoom,
        "wasCapped": bool(plan["was_capped"]),
        "framesCaptured": n_frames,
        "framesTarget": int(config.get("targetFrames", n_frames)),
        "framesAccepted": accepted,
        "framesRejectedBlur": rej_blur,
        "framesRejectedAlign": rej_align,
        "stoppedEarly": bool(config.get("stoppedEarly", False)),
        "avgShiftPx": avg_shift,
        "avgSubPixelShiftPx": avg_shift % 1.0,
        "avgAbsRotationDeg": avg_rot,
        "bayerDrizzleUsed": bool(can_bayer),
        "hdrBracketingUsed": hdr_mode,
        "deconvolutionIterations": deconv_iters,
        "processingTimeMs": total_ms,
        "formatLabel": f"PC-{config.get('format', 'RAW')}",
        "stackMode": mode,
        "trueRawBayerUsed": bool(is_precision and can_bayer and n_frames >= 24),
        "caCorrected": ca_applied,
        "estimatedPsfSigma": eff_sigma,
        "avgLocalTilePx": 0.0,
    }

    return {
        "stats": stats,
        "stage1_lin": stage1_np,
        "final_lin": final_lin,
        "ref_lin": ref_out,
        "sharpeningStrength": sharpen_amt,
        "sharpeningSigma": sharp_sigma,
        "diagnostics": {
            "device": str(device),
            "alignDrizzleSec": round(t_align, 3),
            "totalSec": round(total_ms / 1000.0, 3),
            "refIdx": ref_idx,
            "refSharpness": ref_sharp,
            "medianSharpness": med_score,
            "thresholdUsed": thr,
            "drizzleSigmaPx": sigma_out,
            "interpWeight": interp_w,
            "caShift": ca_info,
            "frames": per_frame_diag,
        },
    }


# -----------------------------------------------------------------------------
# Session runner (saves raw burst + outputs for inspection!)
# -----------------------------------------------------------------------------
def save_session_outputs(out_dir: Path, res: dict[str, Any], is_precision: bool) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tone = auto_stretch_params(res["final_lin"]) if is_precision else {
        "exposureEv": 0.0, "shadowsLift": 0.0, "highlightsRecovery": 0.30, "contrast": 0.0, "blackPoint": 0.0
    }
    final_srgb = tone_map_rgb_np(res["final_lin"], tone)
    ref_srgb = tone_map_rgb_np(res["ref_lin"], tone)

    final_path = out_dir / "stacked_final.png"
    final16_path = out_dir / "stacked_final_16bit.png"
    ref_path = out_dir / "reference_f0.png"
    diag_path = out_dir / "diagnostics.json"

    final_path.write_bytes(encode_png_bytes(final_srgb, bits=8))
    final16_path.write_bytes(encode_png_bytes(final_srgb, bits=16))
    ref_path.write_bytes(encode_png_bytes(ref_srgb, bits=8))
    diag_path.write_text(json.dumps(
        {"stats": res["stats"], "diagnostics": res["diagnostics"]},
        indent=2,
        default=lambda o: int(o) if isinstance(o, np.integer) else float(o),
    ))
    return {
        "dir": str(out_dir),
        "finalPng": str(final_path),
        "final16Png": str(final16_path),
        "refPng": str(ref_path),
        "diagJson": str(diag_path),
    }


def make_result_packet(res: dict[str, Any], saved_paths: dict[str, str], gpu_name: str) -> bytes:
    """Packs compact float16 linear Stage-1 base (<=1024px) + ref linear base (<=512px) + JSON stats."""
    s1 = res["stage1_lin"]
    max_base = 1024
    if max(s1.shape[0], s1.shape[1]) > max_base:
        r = max_base / max(s1.shape[0], s1.shape[1])
        base_lin = cv2.resize(s1, (max(2, round(s1.shape[1] * r)), max(2, round(s1.shape[0] * r))), interpolation=cv2.INTER_AREA)
    else:
        base_lin = s1
    bh, bw, _ = base_lin.shape
    base_f16 = np.ascontiguousarray(np.clip(base_lin, 0.0, 65504.0).astype("<f2")).tobytes()

    ref = res["ref_lin"]
    max_ref = 512
    if max(ref.shape[0], ref.shape[1]) > max_ref:
        r = max_ref / max(ref.shape[0], ref.shape[1])
        ref_small = cv2.resize(ref, (max(2, round(ref.shape[1] * r)), max(2, round(ref.shape[0] * r))), interpolation=cv2.INTER_AREA)
    else:
        ref_small = ref
    rh, rw, _ = ref_small.shape
    ref_f16 = np.ascontiguousarray(np.clip(ref_small, 0.0, 65504.0).astype("<f2")).tobytes()

    meta = {
        "stats": res["stats"],
        "baseWidth": bw,
        "baseHeight": bh,
        "refWidth": rw,
        "refHeight": rh,
        "sharpeningStrength": res["sharpeningStrength"],
        "sharpeningSigma": res["sharpeningSigma"],
        "gpuName": gpu_name,
        "savedDir": Path(saved_paths["dir"]).name if saved_paths.get("dir") else "",
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return U32_STRUCT.pack(len(meta_bytes)) + meta_bytes + U32_STRUCT.pack(len(base_f16)) + base_f16 + U32_STRUCT.pack(len(ref_f16)) + ref_f16


def start_discovery_server(
    tcp_port: int,
    gpu_name: str,
    device_str: str,
    save_burst: bool,
    stop_event: threading.Event,
    discovery_port: int = DISCOVERY_PORT,
) -> Optional[threading.Thread]:
    """Respond to LAN UDP discovery beacons so phones can find this PC with one tap."""
    try:
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        udp.bind(("0.0.0.0", discovery_port))
        udp.settimeout(0.5)
    except OSError as exc:
        print(f"[i] LAN auto-discovery disabled (UDP :{discovery_port} unavailable: {exc})")
        return None

    payload = json.dumps({
        "app": "RayleighStack",
        "version": SERVER_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "port": tcp_port,
        "gpuName": gpu_name,
        "device": device_str,
        "cpuCores": os.cpu_count() or 1,
        "saveBursts": save_burst,
    }, separators=(",", ":")).encode("utf-8")

    def _loop() -> None:
        try:
            while not stop_event.is_set():
                try:
                    data, raddr = udp.recvfrom(256)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if data.strip() == DISCOVERY_MAGIC:
                    try:
                        udp.sendto(payload, raddr)
                    except OSError:
                        pass
        finally:
            udp.close()

    thread = threading.Thread(target=_loop, name="rayleighstack-discovery", daemon=True)
    thread.start()
    return thread


def handle_client(
    conn: socket.socket,
    addr: tuple[str, int],
    device: torch.device,
    gpu_name: str,
    save_burst: bool,
    capture_root: Path,
) -> None:
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(SOCKET_TIMEOUT_SEC)
    lock = threading.Lock()
    raw_bin_file = None
    meta_jsonl_file = None
    job_acquired = False
    print(f"[+] Connected: {addr[0]}:{addr[1]}")
    try:
        first = recv_packet(conn)
        if first is None:
            return
        mtype, payload = first
        if mtype != MSG_HELLO:
            send_json(conn, lock, MSG_ERROR, {"message": f"Expected HELLO, got {mtype}"})
            return
        hello = json.loads(payload.decode("utf-8"))
        client_proto = int(hello.get("protocolVersion", PROTOCOL_VERSION))
        if client_proto != PROTOCOL_VERSION:
            send_json(conn, lock, MSG_ERROR, {
                "message": f"Protocol mismatch (app v{client_proto}, server v{PROTOCOL_VERSION}). Update RayleighStack or pc_server.",
            })
            return
        if hello.get("probe"):
            send_json(conn, lock, MSG_PROBE_OK, {
                "gpuName": gpu_name,
                "device": str(device),
                "cpuCores": os.cpu_count() or 1,
                "saveBursts": save_burst,
                "version": SERVER_VERSION,
                "protocolVersion": PROTOCOL_VERSION,
                "lanIps": get_lan_ips(),
            })
            return

        if not _GPU_JOB_SEM.acquire(blocking=False):
            send_json(conn, lock, MSG_ERROR, {
                "message": "PC server is busy stacking another burst. Please try again shortly.",
            })
            return
        job_acquired = True

        mode = str(hello.get("mode", "PRECISION")).upper()
        if mode not in ("MOON_FAST", "PRECISION"):
            send_json(conn, lock, MSG_ERROR, {"message": f"Unsupported mode: {mode}"})
            return
        fmt = str(hello.get("format", "RAW")).upper()
        if fmt not in ("RAW", "YUV", "JPEG"):
            send_json(conn, lock, MSG_ERROR, {"message": f"Unsupported format: {fmt}"})
            return
        cw = int(hello["cropWidth"])
        ch = int(hello["cropHeight"])
        if not (16 <= cw <= MAX_CROP_DIM and 16 <= ch <= MAX_CROP_DIM):
            send_json(conn, lock, MSG_ERROR, {"message": f"Invalid crop size {cw}x{ch} (allowed 16..{MAX_CROP_DIM})"})
            return
        full_w = int(hello.get("fullWidth", cw))
        full_h = int(hello.get("fullHeight", ch))
        rot_deg = int(hello.get("rotationDegrees", 0))
        target_n = max(1, min(MAX_FRAMES, int(hello.get("targetFrames", 128))))
        cfa = int(hello.get("cfa", 0))
        black_levels = hello.get("blackLevels", [0.0, 0.0, 0.0, 0.0])
        white_level = float(hello.get("whiteLevel", 1023.0))
        is_precision = mode == "PRECISION"

        ts_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = capture_root / f"{ts_name}_{mode.lower()}_{fmt.lower()}_{cw}x{ch}_{target_n}f"
        if save_burst:
            session_dir.mkdir(parents=True, exist_ok=True)
            (session_dir / "manifest.json").write_text(json.dumps(hello, indent=2), encoding="utf-8")
            raw_bin_file = open(session_dir / "raw_frames.bin", "wb")
            meta_jsonl_file = open(session_dir / "frames_meta.jsonl", "w", encoding="utf-8")

        ccm: Optional[np.ndarray] = None
        shading_map: Optional[np.ndarray] = None
        shading_cols = 0
        shading_rows = 0

        frames_rgb: list[np.ndarray] = []
        cfas: list[int] = []
        exp_scales: list[float] = []
        raw_frames_buf: list[bytes] = []
        fmetas_buf: list[dict[str, Any]] = []
        use_mfsr_buffer = device.type == "cuda" and fmt == "RAW" and is_precision
        stopped_early = False
        recv_t0 = time.perf_counter()

        print(f"[*] Burst {mode} {fmt} {cw}x{ch} target={target_n} rot={rot_deg} cfa={cfa} save={save_burst} mfsr={use_mfsr_buffer}")
        while True:
            pkt = recv_packet(conn)
            if pkt is None:
                stopped_early = True
                break
            ptype, ppay = pkt
            if ptype == MSG_CANCEL:
                print("[!] Burst cancelled by client")
                return
            if ptype == MSG_FINISH:
                if ppay:
                    stopped_early = bool(json.loads(ppay.decode("utf-8")).get("stoppedEarly", False))
                break
            if ptype == MSG_CALIBRATION:
                (meta_len,) = U32_STRUCT.unpack_from(ppay, 0)
                cal_meta = json.loads(ppay[4 : 4 + meta_len].decode("utf-8"))
                new_ccm = normalize_ccm(cal_meta.get("ccm"))
                if new_ccm is not None:
                    ccm = new_ccm
                s_cols = int(cal_meta.get("shadingCols", 0))
                s_rows = int(cal_meta.get("shadingRows", 0))
                gain_bytes = ppay[4 + meta_len :]
                if s_cols >= 2 and s_rows >= 2 and len(gain_bytes) == s_cols * s_rows * 4 * 4:
                    shading_map = np.frombuffer(gain_bytes, dtype="<f4").copy()
                    shading_cols, shading_rows = s_cols, s_rows
                if save_burst:
                    np.savez(
                        session_dir / "calibration.npz",
                        ccm=ccm if ccm is not None else np.zeros((0,), dtype=np.float32),
                        shading=shading_map if shading_map is not None else np.zeros((0,), dtype=np.float32),
                        shadingCols=shading_cols,
                        shadingRows=shading_rows,
                    )
                continue
            if ptype != MSG_FRAME:
                continue

            count_cur = len(raw_frames_buf) if use_mfsr_buffer else len(frames_rgb)
            if count_cur >= MAX_FRAMES:
                send_json(conn, lock, MSG_ERROR, {"message": f"Exceeded max frame limit ({MAX_FRAMES})"})
                return

            (meta_len,) = U32_STRUCT.unpack_from(ppay, 0)
            fmeta = json.loads(ppay[4 : 4 + meta_len].decode("utf-8"))
            raw_bytes = ppay[4 + meta_len :]
            if raw_bin_file is not None and meta_jsonl_file is not None:
                raw_bin_file.write(raw_bytes)
                meta_jsonl_file.write(json.dumps({**fmeta, "byteLen": len(raw_bytes)}) + "\n")

            if use_mfsr_buffer:
                raw_frames_buf.append(raw_bytes)
                fmetas_buf.append(fmeta)
                count = len(raw_frames_buf)
            else:
                exp_s = float(fmeta.get("exposureScale", 1.0))
                if fmt == "RAW":
                    wb = fmeta.get("wbGains", [1.8, 1.0, 1.0, 1.5])
                    sx = int(fmeta.get("startX", (full_w - cw) // 2))
                    sy = int(fmeta.get("startY", (full_h - ch) // 2))
                    rgb, f_cfa = decode_raw_frame(
                        raw_bytes, cw, ch, cfa, black_levels, white_level, wb, rot_deg,
                        sx, sy, full_w, full_h, ccm, shading_map, shading_cols, shading_rows,
                        suppress_hot=is_precision, exposure_scale=exp_s,
                    )
                elif fmt == "YUV":
                    rgb, f_cfa = decode_yuv_frame(raw_bytes, cw, ch, rot_deg, exp_s)
                else:
                    rgb, f_cfa = decode_jpeg_frame(raw_bytes, exp_s)
                frames_rgb.append(rgb)
                cfas.append(f_cfa)
                exp_scales.append(exp_s)
                count = len(frames_rgb)
            if count <= 10 or count % 16 == 0 or count == target_n:
                dt = max(0.05, time.perf_counter() - recv_t0)
                send_json(conn, lock, MSG_PROGRESS, {
                    "phase": "STREAMING",
                    "captured": count,
                    "target": target_n,
                    "accepted": 0,
                    "rejectedBlur": 0,
                    "rejectedAlign": 0,
                    "detail": f"PC received {count}/{target_n} frames ({count/dt:.1f} fps)",
                    "progress": 0.14 * min(1.0, count / max(1, target_n)),
                    "fps": count / dt,
                    "avgShiftPx": 0.0,
                    "avgRotDeg": 0.0,
                })

        if raw_bin_file is not None:
            raw_bin_file.close()
            raw_bin_file = None
        if meta_jsonl_file is not None:
            meta_jsonl_file.close()
            meta_jsonl_file = None

        n_recv = len(raw_frames_buf) if use_mfsr_buffer else len(frames_rgb)
        if n_recv == 0:
            send_json(conn, lock, MSG_ERROR, {"message": "No frames received by PC server"})
            return

        print(f"[*] Received {n_recv} frames in {time.perf_counter() - recv_t0:.2f}s — stacking on {gpu_name}...")
        cfg = {**hello, "stoppedEarly": stopped_early}
        if use_mfsr_buffer and cfa in (0, 1, 2, 3) and n_recv >= 24:
            res = stack_raw_bayer_mfsr_gpu(
                raw_frames_buf, fmetas_buf, ccm, shading_map, shading_cols, shading_rows,
                cfg, device, on_progress=lambda p: send_json(conn, lock, MSG_PROGRESS, p),
            )
        else:
            if use_mfsr_buffer:
                for raw_bytes, fmeta in zip(raw_frames_buf, fmetas_buf):
                    wb = fmeta.get("wbGains", [1.8, 1.0, 1.0, 1.5])
                    exp_s = float(fmeta.get("exposureScale", 1.0))
                    rgb, f_cfa = decode_raw_frame(
                        raw_bytes, cw, ch, cfa, black_levels, white_level, wb, rot_deg,
                        int(fmeta.get("startX", (full_w - cw) // 2)),
                        int(fmeta.get("startY", (full_h - ch) // 2)),
                        full_w, full_h, ccm, shading_map, shading_cols, shading_rows,
                        suppress_hot=is_precision, exposure_scale=exp_s,
                    )
                    frames_rgb.append(rgb)
                    cfas.append(f_cfa)
                    exp_scales.append(exp_s)
            res = stack_burst_gpu(
                frames_rgb, cfas, exp_scales, cfg, device,
                on_progress=lambda p: send_json(conn, lock, MSG_PROGRESS, p),
            )
        saved = save_session_outputs(session_dir, res, is_precision=is_precision) if save_burst else {}
        res_pkt = make_result_packet(res, saved, gpu_name)
        send_packet(conn, lock, MSG_RESULT, res_pkt)
        st = res["stats"]
        save_note = f" · saved -> {session_dir}" if save_burst else ""
        print(
            f"[✓] Done ({st['formatLabel']}) in {st['processingTimeMs']/1000.0:.2f}s · "
            f"{st['framesAccepted']}/{st['framesCaptured']} kept · "
            f"{st['outputWidth']}x{st['outputHeight']}{save_note}"
        )
    except Exception as e:
        traceback.print_exc()
        run_err = {"message": f"PC server error: {e}"}
        try:
            send_json(conn, lock, MSG_ERROR, run_err)
        except Exception:
            pass
    finally:
        if raw_bin_file is not None:
            raw_bin_file.close()
        if meta_jsonl_file is not None:
            meta_jsonl_file.close()
        if job_acquired:
            _GPU_JOB_SEM.release()
        conn.close()
        print(f"[-] Closed: {addr[0]}:{addr[1]}")


def replay_session(session_dir: Path, device: torch.device, gpu_name: str, override_mode: Optional[str], override_zoom: Optional[int]) -> None:
    manifest = json.loads((session_dir / "manifest.json").read_text())
    if override_mode:
        manifest["mode"] = override_mode
    if override_zoom:
        manifest["targetZoom"] = override_zoom
    mode = manifest.get("mode", "PRECISION")
    fmt = manifest.get("format", "RAW")
    cw = int(manifest["cropWidth"])
    ch = int(manifest["cropHeight"])
    full_w = int(manifest.get("fullWidth", cw))
    full_h = int(manifest.get("fullHeight", ch))
    rot_deg = int(manifest.get("rotationDegrees", 0))
    cfa = int(manifest.get("cfa", 0))
    bl = manifest.get("blackLevels", [0.0, 0.0, 0.0, 0.0])
    wl = float(manifest.get("whiteLevel", 1023.0))
    is_precision = mode == "PRECISION"

    ccm = shading_map = None
    sc = sr = 0
    cal_path = session_dir / "calibration.npz"
    if cal_path.exists():
        cal = np.load(cal_path)
        if cal["ccm"].size == 9:
            ccm = cal["ccm"].reshape(3, 3)
        if cal["shading"].size > 0:
            shading_map = cal["shading"]
            sc, sr = int(cal["shadingCols"]), int(cal["shadingRows"])

    raw_bytes_all = (session_dir / "raw_frames.bin").read_bytes()
    raw_chunks: list[bytes] = []
    fmetas: list[dict[str, Any]] = []
    off = 0
    for line in (session_dir / "frames_meta.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        fmeta = json.loads(line)
        blen = int(fmeta["byteLen"])
        raw_chunks.append(raw_bytes_all[off : off + blen])
        fmetas.append(fmeta)
        off += blen

    use_mfsr = device.type == "cuda" and fmt == "RAW" and is_precision and cfa in (0, 1, 2, 3) and len(raw_chunks) >= 24
    print(f"[*] Replaying {len(raw_chunks)} frames from {session_dir} in {mode} ({'RAW_BAYER_MFSR' if use_mfsr else 'DRIZZLE_RL'}) on {gpu_name}...")
    if use_mfsr:
        res = stack_raw_bayer_mfsr_gpu(
            raw_chunks, fmetas, ccm, shading_map, sc, sr, manifest, device,
            on_progress=lambda p: print(f"  [{p['phase']}] {p['detail']}"),
        )
    else:
        frames_rgb: list[np.ndarray] = []
        cfas: list[int] = []
        exp_scales: list[float] = []
        for chunk, fmeta in zip(raw_chunks, fmetas):
            es = float(fmeta.get("exposureScale", 1.0))
            if fmt == "RAW":
                wb = fmeta.get("wbGains", [1.8, 1.0, 1.0, 1.5])
                rgb, f_cfa = decode_raw_frame(
                    chunk, cw, ch, cfa, bl, wl, wb, rot_deg,
                    int(fmeta.get("startX", (full_w - cw) // 2)),
                    int(fmeta.get("startY", (full_h - ch) // 2)),
                    full_w, full_h, ccm, shading_map, sc, sr,
                    suppress_hot=is_precision, exposure_scale=es,
                )
            elif fmt == "YUV":
                rgb, f_cfa = decode_yuv_frame(chunk, cw, ch, rot_deg, es)
            else:
                rgb, f_cfa = decode_jpeg_frame(chunk, es)
            frames_rgb.append(rgb)
            cfas.append(f_cfa)
            exp_scales.append(es)
        res = stack_burst_gpu(frames_rgb, cfas, exp_scales, manifest, device, on_progress=lambda p: print(f"  [{p['phase']}] {p['detail']}"))
    out_dir = session_dir / f"replay_{mode.lower()}_{manifest.get('targetZoom', 32)}x"
    saved = save_session_outputs(out_dir, res, is_precision=is_precision)
    print(f"[✓] Replay complete ({res['stats']['formatLabel']}): {saved['finalPng']} ({res['stats']['processingTimeMs']/1000.0:.2f}s)")


def main() -> None:
    import signal

    parser = argparse.ArgumentParser(description="RayleighStack PC GPU Offload Server")
    parser.add_argument("--version", action="version", version=f"RayleighStack PC Server {SERVER_VERSION} (protocol v{PROTOCOL_VERSION})")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0; use 127.0.0.1 for USB-only)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"TCP port (default: {DEFAULT_PORT})")
    parser.add_argument("--discovery-port", type=int, default=DISCOVERY_PORT, help=f"UDP discovery port (default: {DISCOVERY_PORT})")
    parser.add_argument("--no-discovery", action="store_true", help="Disable LAN UDP auto-discovery responder")
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode even if GPU is available")
    parser.add_argument("--save-burst", action="store_true", help="Save incoming raw bursts and diagnostics to --capture-dir")
    parser.add_argument("--no-save-burst", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--capture-dir", default=str(CAPTURE_ROOT), help="Directory to store bursts when --save-burst is enabled")
    parser.add_argument("--health", action="store_true", help="Print compute backend diagnostics and exit")
    parser.add_argument("--replay", type=str, default=None, help="Replay a saved session dir offline")
    parser.add_argument("--mode", type=str, default=None, choices=["MOON_FAST", "PRECISION"], help="Override mode for --replay")
    parser.add_argument("--zoom", type=int, default=None, help="Override target zoom for --replay")
    args = parser.parse_args()

    use_cuda = (not args.cpu) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else f"CPU ({os.cpu_count() or 1} threads)"

    if args.health:
        info = {
            "version": SERVER_VERSION,
            "protocolVersion": PROTOCOL_VERSION,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "device": str(device),
            "gpuName": gpu_name,
            "cpuCores": os.cpu_count() or 1,
            "lanIps": get_lan_ips(),
        }
        print(json.dumps(info, indent=2))
        return

    if args.replay:
        replay_session(Path(args.replay), device, gpu_name, args.mode, args.zoom)
        return

    capture_root = Path(args.capture_dir)
    save_burst = bool(args.save_burst) and not bool(args.no_save_burst)
    ips = get_lan_ips()
    stop_event = threading.Event()
    disc_thread = None
    if not args.no_discovery and args.host != "127.0.0.1":
        disc_thread = start_discovery_server(args.port, gpu_name, str(device), save_burst, stop_event, args.discovery_port)

    print("=" * 64)
    print(f"  RayleighStack PC Offload Server v{SERVER_VERSION} (protocol v{PROTOCOL_VERSION})")
    print(f"  Compute  : {gpu_name} ({device})")
    print(f"  Bind     : {args.host}:{args.port}")
    print(f"  USB      : adb reverse tcp:{args.port} tcp:{args.port}  -> phone host: 127.0.0.1")
    if ips and args.host != "127.0.0.1":
        print(f"  Wi-Fi    : {', '.join(ips)} (port {args.port})")
    if disc_thread is not None:
        print(f"  Discovery: ON (UDP :{args.discovery_port} — tap 'Find PC' on phone)")
    else:
        print("  Discovery: OFF")
    print(f"  Captures : {'ON -> ' + str(capture_root.resolve()) if save_burst else 'OFF (pass --save-burst to record)'}")
    print("  Note     : Use only on a trusted private LAN or USB.")
    print("=" * 64)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    srv.settimeout(1.0)

    def _handle_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    try:
        while not stop_event.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(
                target=handle_client,
                args=(conn, addr, device, gpu_name, save_burst, capture_root),
                daemon=True,
            )
            t.start()
    finally:
        print("\n[*] Shutting down cleanly.")
        stop_event.set()
        srv.close()


if __name__ == "__main__":
    main()
