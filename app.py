import base64
import importlib.util
import io
import math
import os
import re
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import cv2
import gdown
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

# DeepFace is optional: if it is missing, the app still works with the YOLO model alone.
DF_OK = importlib.util.find_spec("deepface") is not None

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"

# Google Drive wala Model - Streamlit Cloud pe yahan se download hoga
DRIVE_FILE_ID = "18zLgGpjGZkffNSJVA3sj4etD6OSNIpOG"
DRIVE_URL = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"

# One soft colour per age group, young to old. Used for the boxes drawn on photos and videos.
PALETTE = [
    "#9FD3C7", "#8CC7D8", "#86B3E3", "#8E9DE6", "#A294E4",
    "#BB92DB", "#D791C6", "#E79AA9", "#EDAE92",
]
INK = (27, 26, 47)
DF_WEIGHT = 0.65      # how much DeepFace's age counts, compared with YOLO's age group
DF_SIGMA = 6.0        # DeepFace's typical age error, in years
DF_MAX_SAMPLES = 6    # video: how many times DeepFace checks each person
MAX_SECONDS = 20      # longer videos are trimmed to keep processing quick
MAX_SIDE = 720        # video frames are scaled down so their longest side is at most this

def make_icon():
    """Small app icon for the browser tab: a face-scan mark on violet."""
    s = 128
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, s - 1, s - 1], radius=30, fill=(139, 124, 246, 255))
    w, a, b = 7, 30, 98
    for (x, y, dx, dy) in ((a, a, 1, 1), (b, a, -1, 1), (a, b, 1, -1), (b, b, -1, -1)):
        d.line([x, y, x + 22 * dx, y], fill="white", width=w)
        d.line([x, y, x, y + 22 * dy], fill="white", width=w)
    d.ellipse([52, 46, 76, 70], outline="white", width=6)
    d.arc([42, 66, 86, 104], 200, 340, fill="white", width=6)
    return img

st.set_page_config(
    page_title="AgeSense",
    page_icon=make_icon(),
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  color-scheme: dark;
  --bg: #0D0B16;
  --surface: #151225;
  --surface2: #1C1832;
  --line: rgba(255,255,255,.09);
  --edge: rgba(255,255,255,.17);
  --ink: #F2F0FA;
  --muted: #A9A4C2;
  --accent: #8B7CF6;
  --accent-soft: rgba(139,124,246,.16);
}
html, body { color-scheme: dark; }

/* Canvas */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }
.stApp {
  background:
    radial-gradient(58rem 34rem at 6% -12%, rgba(139,124,246,.15), transparent 60%),
    radial-gradient(48rem 28rem at 100% 0%, rgba(91,141,239,.09), transparent 60%),
    var(--bg) !important;
  background-attachment: fixed !important;
}
.block-container { max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; }
.stApp [data-testid="stHeader"] :where(button, a, span, p, svg) { color: var(--ink) !important; fill: var(--ink) !important; }

/* Text: light on dark, everywhere */
.stApp, .stApp :where(p, span, label, li, h1, h2, h3, h4, h5, small, a, summary) { color: var(--ink) !important; }
.stApp, .stApp :where(p, label, li, button, input, small, summary, h1, h2, h3, h4, h5, [data-testid="stMarkdownContainer"]) {
  font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Brand */
.ag-brand { display: flex; align-items: center; gap: 14px; margin: 0 0 1.4rem 0; }
.ag-logo {
  width: 46px; height: 46px; border-radius: 14px; background: var(--surface2);
  border: 1px solid var(--edge); display: flex; align-items: center; justify-content: center;
}
.ag-logo svg { width: 24px; height: 24px; stroke: #A99BFF; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.ag-brand b { display: block; font-size: 1.4rem; font-weight: 700; letter-spacing: -0.01em; color: var(--ink); line-height: 1.2; }
.stApp .ag-brand span { display: block; font-size: .85rem; color: var(--muted) !important; }

/* Tabs as a top nav */
.stApp [data-baseweb="tab-list"] { gap: 6px; border-bottom: none !important; background: transparent !important; margin-bottom: 1.4rem; }
.stApp [data-baseweb="tab-highlight"], .stApp [data-baseweb="tab-border"] { display: none !important; height: 0 !important; }
.stApp [data-baseweb="tab"], .stApp [role="tab"] {
  height: 42px !important; border-radius: 12px !important; padding: 0 18px !important;
  background: transparent !important; border: 1px solid transparent !important;
}
.stApp [data-baseweb="tab"] p, .stApp [role="tab"] p { font-size: .95rem; font-weight: 500; color: var(--muted) !important; white-space: nowrap; }
.stApp [data-baseweb="tab"]:hover p, .stApp [role="tab"]:hover p { color: var(--ink) !important; }
.stApp [data-baseweb="tab"][aria-selected="true"], .stApp [role="tab"][aria-selected="true"] {
  background: var(--accent-soft) !important; border-color: rgba(139,124,246,.4) !important;
}
.stApp [data-baseweb="tab"][aria-selected="true"] p, .stApp [role="tab"][aria-selected="true"] p { color: var(--ink) !important; }

/* Hero */
.ag-hero h1 {
  font-size: clamp(2.1rem, 3.2vw, 2.9rem); font-weight: 700; line-height: 1.08;
  letter-spacing: -0.025em; margin: .6rem 0 1rem 0; padding: 0;
}
.ag-hero h1 em { font-style: normal; color: #A99BFF; }
.stApp .ag-hero p { font-size: 1rem; line-height: 1.65; color: var(--muted) !important; margin: 0 0 1.7rem 0; }
.ag-point { display: flex; gap: 14px; align-items: flex-start; margin-bottom: 1.2rem; }
.ag-pico {
  width: 38px; height: 38px; border-radius: 12px; background: var(--surface2); border: 1px solid var(--line);
  display: flex; align-items: center; justify-content: center; flex: none;
}
.ag-pico svg { width: 18px; height: 18px; stroke: #A99BFF; fill: none; stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.ag-point b { display: block; font-size: .95rem; font-weight: 600; color: var(--ink); }
.stApp .ag-point span { display: block; font-size: .85rem; line-height: 1.5; color: var(--muted) !important; }

/* Buttons */
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="baseButton-secondary"],
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="baseButton-primary"] {
  border-radius: 12px; min-height: 44px; padding: .5rem 1.3rem; white-space: nowrap;
  border: 1px solid var(--edge); background: var(--surface2) !important; transition: border-color .15s ease;
}
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp [data-testid="stBaseButton-primary"]:hover { border-color: var(--accent); }
.stApp [data-testid="stBaseButton-secondary"] p, .stApp [data-testid="stBaseButton-primary"] p,
.stApp [data-testid="baseButton-secondary"] p, .stApp [data-testid="baseButton-primary"] p { white-space: nowrap; font-weight: 500; }
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="baseButton-primary"] { background: var(--accent) !important; border-color: var(--accent); }
.stApp [data-testid="stBaseButton-primary"] *, .stApp [data-testid="baseButton-primary"] * { color: #FFFFFF !important; }

/* Upload */
.stApp [data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important; border: 1.5px dashed rgba(139,124,246,.55); border-radius: 20px; padding: 2.2rem 1.2rem;
}
.stApp [data-testid="stFileUploaderDropzone"] button { background: var(--accent) !important; border: none; border-radius: 12px; }
.stApp [data-testid="stFileUploaderDropzone"] button * { color: #FFFFFF !important; }
.stApp [data-testid="stFileUploaderDropzoneInstructions"] :where(span, small) { color: var(--muted) !important; }

/* Settings */
.stApp [data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 14px; background: var(--surface); }
.stApp [data-testid="stWidgetLabel"] p { font-size: .88rem; font-weight: 500; }
.stApp video { width: 100%; border-radius: 14px; }

/* Cards */
.ag-card { background: var(--surface); border: 1px solid var(--line); border-radius: 20px; padding: 1rem 1rem 1.1rem 1rem; margin-bottom: 1rem; }
.ag-chead { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin: .1rem .25rem .8rem .25rem; }
.ag-chead b { font-size: .95rem; font-weight: 600; color: var(--ink); }
.stApp .ag-chead span { font-size: .78rem; color: var(--muted) !important; text-align: right; }
.ag-photo { width: 100%; display: block; border-radius: 14px; }
.stApp .ag-fine { font-size: .85rem; line-height: 1.6; color: var(--muted) !important; margin: .7rem .2rem 0 .2rem; }
.ag-hint {
  margin: 1rem 0; padding: 12px 16px; border-radius: 14px; font-size: .9rem; line-height: 1.55;
  background: rgba(245,185,66,.12); border: 1px solid rgba(245,185,66,.3); color: #F5D58B;
}

/* Result panel */
.ag-result { background: var(--surface); border: 1px solid rgba(139,124,246,.38); border-radius: 22px; padding: 1.2rem; margin-bottom: 1rem; }
.ag-rhead { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 1rem; }
.ag-rhead b { font-size: 1.05rem; font-weight: 600; color: var(--ink); }
.ag-status { display: flex; align-items: center; gap: 7px; font-size: .8rem; }
.ag-status i { width: 8px; height: 8px; border-radius: 99px; background: #4ADE80; display: inline-block; }
.ag-status.idle i { background: #6B6788; }
.ag-block { background: var(--surface2); border: 1px solid var(--line); border-radius: 16px; padding: 1rem; margin-bottom: .9rem; }
.ag-top { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.ag-thumb { width: 72px; flex: none; text-align: center; }
.ag-thumb img { width: 72px; height: 72px; object-fit: cover; border-radius: 12px; display: block; }
.stApp .ag-thumb span { display: block; font-size: .72rem; margin-top: 6px; color: var(--muted) !important; }
.ag-pred { flex: 1 1 110px; min-width: 0; }
.stApp .ag-lab { display: block; font-size: .8rem; color: var(--muted) !important; }
.ag-big { display: block; white-space: nowrap; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; color: #B7ABFF; }
.ag-ring { text-align: center; flex: none; }
.ag-ring-wrap { position: relative; width: 76px; height: 76px; }
.ag-ring-wrap svg { width: 76px; height: 76px; display: block; transform: rotate(-90deg); }
.ag-ring-wrap b { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: .95rem; font-weight: 700; color: var(--ink); }
.stApp .ag-ring span { display: block; font-size: .72rem; margin-top: 6px; color: var(--muted) !important; }
.ag-title { font-size: .95rem; font-weight: 600; margin: 0 0 .7rem 0; color: var(--ink); }
.ag-bar-row { display: flex; align-items: center; gap: 12px; margin: .55rem 0; font-size: .85rem; }
.stApp .ag-bl { width: 50px; flex: none; color: var(--muted) !important; }
.ag-track { flex: 1; height: 8px; border-radius: 99px; background: rgba(255,255,255,.08); overflow: hidden; }
.ag-track i { display: block; height: 100%; border-radius: 99px; background: #4A4478; }
.stApp .ag-bp { width: 42px; text-align: right; flex: none; color: var(--muted) !important; }
.ag-bar-row.win .ag-track i { background: var(--accent); }
.stApp .ag-bar-row.win .ag-bl, .stApp .ag-bar-row.win .ag-bp { color: var(--ink) !important; font-weight: 600; }
.ag-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: .9rem; }
.ag-chips span { padding: 7px 13px; border-radius: 99px; background: var(--surface2); border: 1px solid var(--line); font-size: .82rem; }
.stApp .ag-foot { font-size: .78rem; color: var(--muted) !important; margin: .1rem .1rem 0 .1rem; }
.stApp .ag-empty-text { font-size: .92rem; line-height: 1.6; color: var(--muted) !important; margin: 0; }

/* How it works / Model / About */
.ag-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-bottom: 1.4rem; }
.ag-step { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem; }
.ag-num {
  width: 32px; height: 32px; border-radius: 10px; background: var(--accent-soft); color: #B7ABFF;
  display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .9rem; margin-bottom: .8rem;
}
.ag-step b { display: block; font-size: 1rem; margin-bottom: .3rem; color: var(--ink); }
.stApp .ag-step span { display: block; font-size: .9rem; line-height: 1.55; color: var(--muted) !important; }
.ag-metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 14px; margin-bottom: 1.2rem; }
.ag-metric { background: var(--surface); border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.2rem; }
.stApp .ag-metric span { display: block; font-size: .82rem; color: var(--muted) !important; }
.ag-metric b { display: block; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; color: var(--ink); }
.ag-plot { background: #FFFFFF; border-radius: 14px; padding: 10px; }
.ag-plot img { width: 100%; display: block; }
.ag-legend { display: flex; flex-wrap: wrap; gap: 6px; margin-top: .4rem; }
.stApp .ag-legend span { border-radius: 99px; padding: 5px 12px; font-size: .8rem; font-weight: 600; color: #1B1A2F !important; }
.ag-meta div { padding: 10px 0; border-top: 1px solid var(--line); }
.ag-meta div:first-child { border-top: none; }
.stApp .ag-meta span { display: block; font-size: .78rem; color: var(--muted) !important; }
.ag-meta b { display: block; font-size: .95rem; font-weight: 500; color: var(--ink); line-height: 1.5; }
.stApp .ag-footer { text-align: center; font-size: .82rem; color: var(--muted) !important; margin-top: 2.5rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LOGO_SVG = (
    '<svg viewBox="0 0 24 24"><path d="M4 8V6a2 2 0 0 1 2-2h2"/><path d="M16 4h2a2 2 0 0 1 2 2v2"/>'
    '<path d="M20 16v2a2 2 0 0 1-2 2h-2"/><path d="M8 20H6a2 2 0 0 1-2-2v-2"/>'
    '<circle cx="12" cy="10.5" r="2.4"/><path d="M7.8 17c.9-2 2.4-3 4.2-3s3.3 1 4.2 3"/></svg>'
)
ICON_SHIELD = '<svg viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6z"/></svg>'
ICON_MEDIA = '<svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-4-7 6"/></svg>'
ICON_BARS = '<svg viewBox="0 0 24 24"><path d="M5 19v-8"/><path d="M12 19V5"/><path d="M19 19v-6"/></svg>'

# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------
def age_key(name: str) -> int:
    """Sort key so '6-10' comes before '11-15' and '60-' comes last."""
    m = re.match(r"\d+", str(name))
    return int(m.group()) if m else 999

def show_name(n: str) -> str:
    """The model calls the oldest group '60-'. Show it as '60+'."""
    return n[:-1] + "+" if str(n).endswith("-") else str(n)

def ring_html(p: float) -> str:
    r = 34
    c = 2 * math.pi * r
    return (
        '<div class="ag-ring-wrap"><svg viewBox="0 0 84 84">'
        f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="rgba(255,255,255,.10)" stroke-width="7"/>'
        f'<circle cx="42" cy="42" r="{r}" fill="none" stroke="#8B7CF6" stroke-width="7" stroke-linecap="round" '
        f'stroke-dasharray="{c * max(0.0, min(p, 1.0)):.1f} {c:.1f}"/></svg>'
        f'<b>{p:.0%}</b></div>'
    )

def bars_html(order, dist, winner) -> str:
    rows = []
    for n in order:
        v = dist.get(n, 0.0)
        cls = "ag-bar-row win" if n == winner else "ag-bar-row"
        rows.append(
            f'<div class="{cls}"><span class="ag-bl">{show_name(n)}</span>'
            f'<div class="ag-track"><i style="width:{v * 100:.0f}%"></i></div>'
            f'<span class="ag-bp">{v:.0%}</span></div>'
        )
    return "".join(rows)

def face_thumb_uri(image, box, size=168, pad=0.3) -> str:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image.crop((max(0, int(x1 - w * pad)), max(0, int(y1 - h * pad)),
                       min(image.width, int(x2 + w * pad)), min(image.height, int(y2 + h * pad))))
    crop.thumbnail((size, size))
    return to_data_uri(crop, 85)

def human_size(n: int) -> str:
    return f"{n / 1048576:.1f} MB" if n >= 1048576 else f"{max(n / 1024, 1):.0f} KB"

def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

@lru_cache(maxsize=16)
def load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()

def to_data_uri(img: Image.Image, quality: int = 90) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

@st.cache_data(show_spinner=False)
def file_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()

@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    return YOLO(path)

def find_image(*names):
    for n in names:
        p = BASE_DIR / n
        if p.exists():
            return p
    return None

def get_metrics(model):
    """Read the validation metrics saved inside best.pt, if present."""
    try:
        ckpt = getattr(model, "ckpt", None) or {}
        tm = ckpt.get("train_metrics") or {}
        keys = [
            ("Precision", "metrics/precision(B)"),
            ("Recall", "metrics/recall(B)"),
            ("mAP50", "metrics/mAP50(B)"),
            ("mAP50-95", "metrics/mAP50-95(B)"),
        ]
        return [(label, float(tm[k])) for label, k in keys if k in tm]
    except Exception:
        return []

def draw_boxes(image: Image.Image, items, color_map) -> Image.Image:
    """Draw soft rounded boxes with a colour-coded label pill.
    items: list of (x1, y1, x2, y2, age_group_name, confidence)."""
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    stroke = max(3, int(min(w, h) * 0.006))
    fs = max(14, int(min(w, h) * 0.032))
    font = load_font(fs)

    for item in items:
        x1, y1, x2, y2, name, conf = item[:6]
        extra = item[6] if len(item) > 6 else ""
        idx = item[7] if len(item) > 7 else None
        col = hex_to_rgb(color_map[name])
        radius = int(max(0, min(stroke * 3, (x2 - x1) / 2, (y2 - y1) / 2)))

        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, outline=(255, 255, 255, 235), width=stroke + 2)
        draw.rounded_rectangle([x1, y1, x2, y2], radius=radius, outline=col + (255,), width=stroke)

        label = f"{show_name(name)}  {extra}  {conf:.0%}" if extra else f"{show_name(name)}  {conf:.0%}"
        if idx is not None:
            label = f"{idx}  {label}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        padx, pady = int(fs * 0.6), int(fs * 0.4)
        pw, ph = tw + 2 * padx, th + 2 * pady
        px = min(max(x1, 0), max(w - pw, 0))
        py = y1 - ph - 4
        if py < 0:
            py = y1 + 4
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=ph // 2, fill=col + (255,))
        draw.text((px + padx - tb[0], py + pady - tb[1]), label, font=font, fill=INK + (255,))
    return img

def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def dedupe(dets, thr=0.5):
    """Keep one box per face: drop a box that overlaps a more confident one."""
    kept = []
    for d in sorted(dets, key=lambda d: d[2], reverse=True):
        if all(iou_xyxy(d[0], k[0]) < thr for k in kept):
            kept.append(d)
    return kept

@st.cache_resource(show_spinner=False)
def get_deepface():
    """Load DeepFace only when it is first needed (it pulls in TensorFlow)."""
    try:
        from deepface import DeepFace
        return DeepFace
    except Exception:
        return None

def deepface_face(bgr, box, pad=0.25):
    """Ask DeepFace for the age and gender of one face that YOLO already found.
    Returns (age in years, 'Man' or 'Woman', gender confidence 0-1), or None if it fails."""
    DeepFace = get_deepface()
    if DeepFace is None:
        return None
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, y1 = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))
    x2, y2 = min(w, int(x2 + bw * pad)), min(h, int(y2 + bh * pad))
    if x2 - x1 < 24 or y2 - y1 < 24:
        return None
    crop = np.ascontiguousarray(bgr[y1:y2, x1:x2])
    try:
        try:
            r = DeepFace.analyze(crop, actions=["age", "gender"], detector_backend="skip",
                                 enforce_detection=False, silent=True)
        except TypeError:                       # older DeepFace versions have no 'silent'
            r = DeepFace.analyze(crop, actions=["age", "gender"], detector_backend="skip",
                                 enforce_detection=False)
        r = r[0] if isinstance(r, list) else r
        gender = str(r.get("dominant_gender") or "").capitalize()
        probs = r.get("gender") or {}
        raw = float(probs.get(gender, probs.get(gender.lower(), 0.0)))
        return float(r["age"]), gender, (raw / 100.0 if raw > 1 else raw)
    except Exception:
        return None

def group_bounds(group_names):
    """Age groups as half-year edges, young to old: '21-30' -> (20.5, 30.5), '60-' -> (60.5, inf)."""
    parsed = []
    for n in group_names:
        m = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", str(n))
        if m:
            parsed.append((n, int(m.group(1)), int(m.group(2))))
            continue
        m = re.match(r"^\s*(\d+)\s*[-+]\s*$", str(n))
        parsed.append((n, int(m.group(1)) if m else 999, None))
    parsed.sort(key=lambda p: p[1])
    out, lo_edge = [], -math.inf
    for n, _, hi in parsed:
        hi_edge = math.inf if hi is None else hi + 0.5
        out.append((n, lo_edge, hi_edge))
        lo_edge = hi_edge
    return out

def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def detect(model, source, conf, iou):
    """YOLO detection with one box per face. Returns [(box, class_id, confidence)]."""
    res = model.predict(source, conf=conf, iou=iou, agnostic_nms=True, verbose=False)[0]
    dets = []
    if res.boxes is not None:
        for b in res.boxes:
            dets.append((tuple(float(v) for v in b.xyxy[0].tolist()), int(b.cls[0]), float(b.conf[0])))
    return dedupe(dets)

def prepare_image(data: bytes) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    img.thumbnail((1600, 1600))
    return img

class SimpleTracker:
    """Follows each person across frames. Every person (track) collects confidence-weighted
    votes for an age group, so the final label reflects the whole video, not one frame."""

    def __init__(self, min_iou=0.15, max_missed=15):
        self.min_iou, self.max_missed = min_iou, max_missed
        self.tracks, self.done, self._next, self.all = [], [], 1, {}

    def _score(self, t_box, d_box):
        v = iou_xyxy(t_box, d_box)
        if v >= self.min_iou:
            return 1.0 + v
        # fast movers: also accept a box whose centre is close to the previous one
        dx = ((t_box[0] + t_box[2]) - (d_box[0] + d_box[2])) / 2
        dy = ((t_box[1] + t_box[3]) - (d_box[1] + d_box[3])) / 2
        dist = (dx * dx + dy * dy) ** 0.5
        limit = 0.75 * max(t_box[2] - t_box[0], t_box[3] - t_box[1], 1.0)
        return 1.0 - dist / limit if dist < limit else 0.0

    def update(self, dets):
        """dets: list of (box, class_id, confidence). Returns list of (box, track_id, confidence, hits so far)."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(dets):
                sc = self._score(t["box"], d[0])
                if sc > 0:
                    pairs.append((sc, ti, di))
        pairs.sort(reverse=True)

        used_t, assigned = set(), {}
        for _, ti, di in pairs:
            if ti in used_t or di in assigned:
                continue
            used_t.add(ti)
            assigned[di] = self.tracks[ti]
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t["missed"] += 1

        out = []
        for di, (box, cls, conf) in enumerate(dets):
            t = assigned.get(di)
            if t is None:
                t = {"id": self._next, "box": box, "hits": 0, "missed": 0, "votes": {}, "n": {}}
                self._next += 1
                self.tracks.append(t)
                self.all[t["id"]] = t
            t["box"], t["missed"] = box, 0
            t["hits"] += 1
            t["votes"][cls] = t["votes"].get(cls, 0.0) + conf
            t["n"][cls] = t["n"].get(cls, 0) + 1
            out.append((box, t["id"], conf, t["hits"]))

        alive = []
        for t in self.tracks:
            (self.done if t["missed"] > self.max_missed else alive).append(t)
        self.tracks = alive
        return out

    def final(self, min_hits=3):
        """track id -> (winning age group id, its average confidence). Very short tracks are ignored."""
        res = {}
        for t in self.tracks + self.done:
            if t["hits"] >= min_hits:
                cls = max(t["votes"], key=t["votes"].get)
                res[t["id"]] = (cls, t["votes"][cls] / t["n"][cls])
        return res

    def yolo_vec(self, tid, names):
        """How strongly YOLO supported each age group for this person over the whole video."""
        t = self.all[tid]
        return {names[c]: v / max(t["hits"], 1) for c, v in t["votes"].items()}

class VideoOut:
    """Writes an H.264 mp4 that browsers can play. Falls back to mp4v (download only)."""

    def __init__(self, path, fps, size):
        self.path, self.fps, self.size = path, fps, size
        self.playable, self._w, self._cv = True, None, None
        try:
            import imageio.v2 as imageio
            self._w = imageio.get_writer(
                path, format="FFMPEG", mode="I", fps=fps, codec="libx264", quality=7,
                pixelformat="yuv420p", macro_block_size=1, ffmpeg_log_level="error",
                ffmpeg_params=["-movflags", "+faststart"],
            )
        except Exception:
            self._fallback()

    def _fallback(self):
        self._w, self.playable = None, False
        self._cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)

    def write(self, rgb):
        if self._w is not None:
            try:
                self._w.append_data(rgb)
                return
            except Exception:
                self._fallback()
        self._cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._w is not None:
            self._w.close()
        if self._cv is not None:
            self._cv.release()

def read_frames(path, max_frames):
    """Yield (index, BGR frame) scaled down, with even width and height."""
    cap = cv2.VideoCapture(path)
    try:
        idx = 0
        while idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                return
            h, w = frame.shape[:2]
            scale = min(1.0, MAX_SIDE / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            yield idx, frame[: h - h % 2, : w - w % 2]      # H.264 needs even sizes
            idx += 1
    finally:
        cap.release()

def process_video(in_path, out_path, model, names, color_map, conf, iou, stride, use_df, on_progress=None):
    cap = cv2.VideoCapture(in_path)
    if not cap.isOpened():
        raise ValueError("This video could not be opened. Try an MP4 file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 120:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    max_frames = int(fps * MAX_SECONDS)
    target = min(total, max_frames) if total > 0 else max_frames
    bounds = group_bounds(list(names.values()))

    def report(frac):
        if on_progress:
            on_progress(min(frac, 1.0))

    # Pass 1: find faces, follow every person, and let DeepFace check each person a few times.
    tracker, per_frame, current, n = SimpleTracker(), [], [], 0
    samples = {}            # track id -> [(age, gender, gender confidence)] from DeepFace
    for idx, frame in read_frames(in_path, max_frames):
        if idx % stride == 0:
            updated = tracker.update(detect(model, frame, conf, iou))   # frame is BGR, as YOLO expects
            current = [(box, tid) for box, tid, _, _ in updated]
            if use_df:
                for box, tid, _, hits in updated:
                    s = samples.setdefault(tid, [])
                    if len(s) < DF_MAX_SAMPLES and (hits == 2 or (hits > 2 and (hits - 2) % 15 == 0)):
                        info = deepface_face(frame, box)
                        if info:
                            s.append(info)
        per_frame.append(current)
        n = idx + 1
        if idx % 3 == 0:
            report(0.8 * n / max(target, 1))
    if n == 0:
        raise ValueError("No frames could be read from this video.")

    # Each person gets ONE age group and ONE gender for the whole video.
    checks = -(-n // stride)
    base = tracker.final(min_hits=3 if checks >= 8 else 1)
    final = {}
    for tid, (cls, cf) in base.items():
        e = {"group": names[cls], "conf": cf, "age": None, "gender": "", "gconf": None}
        s = samples.get(tid)
        if s:
            age = float(np.median([a for a, _, _ in s]))
            gsum = {}
            for _, g, gc in s:
                gsum[g] = gsum.get(g, 0.0) + gc
            gender = max(gsum, key=gsum.get)
            group, c = fuse(age, tracker.yolo_vec(tid, names), bounds)
            e.update(group=group, conf=c, age=age, gender=gender, gconf=gsum[gender] / len(s))
        final[tid] = e

    # Pass 2: draw the steady labels and write the video.
    out = None
    try:
        for idx, frame in read_frames(in_path, n):
            if idx >= len(per_frame):
                break
            items = []
            for box, tid in per_frame[idx]:
                if tid in final:
                    e = final[tid]
                    items.append((*box, e["group"], e["conf"], e["gender"]))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            drawn = np.asarray(draw_boxes(Image.fromarray(rgb), items, color_map))
            if out is None:
                out = VideoOut(out_path, fps, (frame.shape[1], frame.shape[0]))
            out.write(drawn)
            if idx % 3 == 0:
                report(0.8 + 0.2 * (idx + 1) / n)
    finally:
        if out is not None:
            out.close()
    if out is None:
        raise ValueError("No frames could be read from this video.")

    groups, genders = {}, {}
    for e in final.values():
        groups[e["group"]] = groups.get(e["group"], 0) + 1
        if e["gender"]:
            genders[e["gender"]] = genders.get(e["gender"], 0) + 1
    return {
        "people": sum(groups.values()), "groups": groups, "genders": genders,
        "df_used": any(e["age"] is not None for e in final.values()),
        "seconds": n / fps,
        "trimmed": (total > max_frames) if total > 0 else n >= max_frames,
        "playable": out.playable,
    }

def fuse_scores(age, yolo_vec, bounds, w_df=DF_WEIGHT, sigma=DF_SIGMA):
    """Blend DeepFace's age with YOLO's age-group votes.
    DeepFace's age becomes a probability for every age group (an age is only accurate to a few years),
    YOLO adds its own confidence for the group it chose. Returns {age group: share of the total score}."""
    scores = {}
    for n, lo, hi in bounds:
        p = _phi((hi - age) / sigma) - _phi((lo - age) / sigma)
        scores[n] = w_df * p + (1.0 - w_df) * yolo_vec.get(n, 0.0)
    total = sum(scores.values()) or 1.0
    return {n: v / total for n, v in scores.items()}

def fuse(age, yolo_vec, bounds, w_df=DF_WEIGHT, sigma=DF_SIGMA):
    """Returns (best age group, its share of the score)."""
    dist = fuse_scores(age, yolo_vec, bounds, w_df, sigma)
    best = max(dist, key=dist.get)
    return best, dist[best]

@st.cache_data(show_spinner=False, max_entries=8)
def analyze_photo(data: bytes, conf, iou, use_df):
    """Find every face, then refine each one with DeepFace. Cached, so clicking a button
    on the page does not run the heavy models again."""
    t0 = time.perf_counter()
    image = prepare_image(data)
    bounds = group_bounds(list(names.values()))
    bgr = np.asarray(image)[:, :, ::-1]
    people, df_hit = [], False
    for box, cls, cf in detect(model, image, conf, iou):
        yolo_name = names[cls]
        p = {
            "box": box, "group": yolo_name, "conf": cf, "age": None, "gender": "", "gconf": None,
            "dist": {n: (cf if n == yolo_name else 0.0) for n, _, _ in bounds},
        }
        info = deepface_face(bgr, box) if use_df else None
        if info:
            age, gender, gconf = info
            dist = fuse_scores(age, {yolo_name: cf}, bounds)
            group = max(dist, key=dist.get)
            p.update(group=group, conf=dist[group], age=age, gender=gender, gconf=gconf, dist=dist)
            df_hit = True
        people.append(p)
    people.sort(key=lambda p: p["box"][0])          # left to right, so they are Person 1, 2, 3...
    return people, df_hit, time.perf_counter() - t0

# ---------------------------------------------------------------------------
# Model - Drive se download hoga agar best.pt paas me nahi hai
# ---------------------------------------------------------------------------
if not MODEL_PATH.exists():
    with st.spinner("Model pehli baar Google Drive se download ho raha hai... 1-2 min ruk jao"):
        try:
            gdown.download(DRIVE_URL, str(MODEL_PATH), quiet=False)
        except Exception as e:
            st.error(f"Model download nahi hua. Drive pe 'Anyone with link' on karo. Error: {e}")
            st.stop()
    if not MODEL_PATH.exists():
        st.error("best.pt download nahi hua. Drive link pe 'Anyone with link' on hai ya nahi check karo.")
        st.stop()

model = load_model(str(MODEL_PATH))
names = model.names
ordered = sorted(names.values(), key=age_key)
color_map = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(ordered)}

for key, default in (("mode", "photo"), ("photo_n", 0), ("video_n", 0), ("video_result", None)):
    st.session_state.setdefault(key, default)
if st.session_state.mode not in ("photo", "video"):
    st.session_state.mode = "photo"

def set_mode(m):
    st.session_state.mode = m

def reset_photo():
    st.session_state.photo_n += 1

def reset_video():
    st.session_state.video_n += 1
    st.session_state.video_result = None

# ---------------------------------------------------------------------------
# Header and navigation
# ---------------------------------------------------------------------------
st.markdown(
    f'<div class="ag-brand"><div class="ag-logo">{LOGO_SVG}</div>'
    "<div><b>AgeSense</b><span>Age group prediction</span></div></div>",
    unsafe_allow_html=True,
)
tab_predict, tab_how, tab_model, tab_about = st.tabs(["Predict", "How it works", "Model", "About"])

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
with tab_predict:
    left, center, right = st.columns([0.85, 1.2, 1.15], gap="large")

    # ---- Left: intro and settings ----
    with left:
        st.markdown(
            '<div class="ag-hero"><h1>Age Group <em>Prediction</em></h1>'
            "<p>Upload a face photo or a short video. AgeSense finds each face, then estimates "
            "the age group and gender.</p>"
            f'<div class="ag-point"><div class="ag-pico">{ICON_SHIELD}</div>'
            "<div><b>Private by design</b><span>Photos are processed in memory and are not saved.</span></div></div>"
            f'<div class="ag-point"><div class="ag-pico">{ICON_MEDIA}</div>'
            "<div><b>Photos and videos</b><span>Clips up to 20 seconds, with one steady label per person.</span></div></div>"
            f'<div class="ag-point"><div class="ag-pico">{ICON_BARS}</div>'
            "<div><b>Honest numbers</b><span>The model's real scores are on the Model tab.</span></div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Settings"):
            conf_thres = st.slider(
                "Minimum confidence", 0.05, 0.90, 0.25, 0.05,
                help="Lower it to catch more faces. Raise it to keep only the surest detections.",
            )
            iou_thres = st.slider(
                "Overlap filter", 0.10, 0.90, 0.45, 0.05,
                help="Controls how overlapping boxes around the same face are merged.",
            )
            stride = st.slider(
                "Video: check every N frames", 1, 5, 2, 1,
                help="Higher is faster, but boxes update less often. Only used for videos.",
            )
            use_df = st.toggle(
                "Refine with DeepFace", value=DF_OK, disabled=not DF_OK,
                help="DeepFace estimates each person's age and gender and sharpens the YOLO age group. "
                     "The first run downloads its models and can take a minute.",
            )
            if not DF_OK:
                st.caption("DeepFace is not installed on this server, so only the YOLO model is used.")

    # ---- Centre: upload and preview ----
    photo_ctx, video_ctx = None, None
    with center:
        b1, b2, _ = st.columns([1, 1, 1.4], gap="small")
        for col, mid, label in ((b1, "photo", "Photo"), (b2, "video", "Video")):
            with col:
                st.button(
                    label, key=f"mode_{mid}", on_click=set_mode, args=(mid,),
                    type="primary" if st.session_state.mode == mid else "secondary",
                )
        mode = st.session_state.mode

        if mode == "photo":
            up = st.file_uploader(
                "Upload a photo", type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed", key=f"photo_up_{st.session_state.photo_n}",
            )
            if up is None:
                st.markdown(
                    '<p class="ag-fine">JPG, PNG or WebP. Clear, front-facing faces work best.</p>',
                    unsafe_allow_html=True,
                )
            else:
                data = up.getvalue()
                image = None
                try:
                    orig_w, orig_h = Image.open(io.BytesIO(data)).size
                    image = prepare_image(data)
                except Exception:
                    st.error("This file could not be read as an image. Try another JPG, PNG or WebP.")
                if image is not None:
                    wait = "Analyzing faces..." + (" The first run downloads the DeepFace models and can take a minute." if use_df else "")
                    with st.spinner(wait):
                        people, df_hit, elapsed = analyze_photo(data, conf_thres, iou_thres, use_df)
                    annotated = (
                        draw_boxes(
                            image,
                            [(*p["box"], p["group"], p["conf"], p["gender"], i) for i, p in enumerate(people, 1)],
                            color_map,
                        )
                        if people else image
                    )
                    st.markdown(
                        '<div class="ag-card"><div class="ag-chead"><b>Uploaded photo</b>'
                        f"<span>{up.name}, {human_size(len(data))}, {orig_w} x {orig_h}</span></div>"
                        f'<img class="ag-photo" src="{to_data_uri(annotated)}"></div>',
                        unsafe_allow_html=True,
                    )
                    photo_ctx = {"people": people, "image": image, "annotated": annotated,
                                 "df_hit": df_hit, "elapsed": elapsed}
        else:
            vid = st.file_uploader(
                "Upload a video", type=["mp4", "mov", "avi", "mkv"],
                label_visibility="collapsed", key=f"video_up_{st.session_state.video_n}",
            )
            if vid is None:
                st.markdown(
                    '<p class="ag-fine">MP4, MOV, AVI or MKV. Clips up to 20 seconds work best, longer videos are '
                    "trimmed. Processing runs on a shared CPU, so a short clip can take a minute or two. "
                    "Your video is deleted from the server as soon as processing ends.</p>",
                    unsafe_allow_html=True,
                )
            else:
                vkey = (vid.name, vid.size, conf_thres, iou_thres, stride, use_df)
                if st.button("Detect ages in video", type="primary", key="run_video"):
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid.name).suffix or ".mp4")
                    tmp.write(vid.getbuffer())
                    tmp.close()
                    out_path = tmp.name + "_out.mp4"
                    bar = st.progress(0.0, text="Starting...")
                    try:
                        summary = process_video(
                            tmp.name, out_path, model, names, color_map, conf_thres, iou_thres, stride, use_df,
                            on_progress=lambda f: bar.progress(f, text=f"Detecting ages... {int(f * 100)}%"),
                        )
                        st.session_state.video_result = {
                            "key": vkey, "summary": summary, "data": Path(out_path).read_bytes(),
                        }
                    except Exception as e:
                        st.session_state.video_result = None
                        st.error(f"Could not process this video. {e}")
                    finally:
                        bar.empty()
                        for f in (tmp.name, out_path):
                            try:
                                os.remove(f)
                            except OSError:
                                pass

                vres = st.session_state.get("video_result")
                ready = bool(vres) and vres["key"] == vkey
                st.markdown(
                    f'<div class="ag-chead" style="margin-top:1rem"><b>Your video</b>'
                    f"<span>{vid.name}, {human_size(vid.size)}</span></div>",
                    unsafe_allow_html=True,
                )
                st.video(vid)
                if ready and vres["summary"]["playable"]:
                    st.markdown(
                        '<div class="ag-chead" style="margin-top:1.2rem"><b>Result</b>'
                        "<span>Age group and gender on every person</span></div>",
                        unsafe_allow_html=True,
                    )
                    st.video(vres["data"], format="video/mp4")
                elif ready:
                    st.markdown(
                        '<div class="ag-hint">Your result is ready, but this server cannot preview it. '
                        "Use the download button to watch it.</div>",
                        unsafe_allow_html=True,
                    )
                elif vres:
                    st.markdown(
                        '<div class="ag-hint">Settings changed. Press Detect ages in video to run it again.</div>',
                        unsafe_allow_html=True,
                    )
                video_ctx = {"ready": ready, "res": vres if ready else None}

    # ---- Right: analysis result ----
    with right:
        if mode == "photo" and photo_ctx is not None:
            people, image = photo_ctx["people"], photo_ctx["image"]
            n = len(people)
            if n == 0:
                st.markdown(
                    '<div class="ag-result"><div class="ag-rhead"><b>Analysis result</b>'
                    '<span class="ag-status idle"><i></i>No faces found</span></div>'
                    '<p class="ag-empty-text">Try a clearer photo, or lower Minimum confidence in Settings.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                sel = 1
                if n > 1:
                    sel = st.radio(
                        "Person", list(range(1, n + 1)), horizontal=True,
                        format_func=lambda i: f"Person {i}", label_visibility="collapsed", key="person_sel",
                    )
                    if sel > n:
                        sel = 1
                p = people[sel - 1]
                chips = ""
                if p["age"] is not None:
                    g = f'{p["gender"]} {p["gconf"]:.0%}' if p["gconf"] is not None else p["gender"]
                    chips = (
                        '<div class="ag-chips">'
                        f"<span>Gender: {g}</span><span>Estimated age: about {int(round(p['age']))}</span></div>"
                    )
                engine = "YOLOv8 and DeepFace" if p["age"] is not None else "YOLOv8 only"
                st.markdown(
                    '<div class="ag-result"><div class="ag-rhead"><b>Analysis result</b>'
                    f'<span class="ag-status"><i></i>{n} face{"s" if n != 1 else ""} found</span></div>'
                    '<div class="ag-block"><div class="ag-top">'
                    f'<div class="ag-thumb"><img src="{face_thumb_uri(image, p["box"])}"><span>Face {sel}</span></div>'
                    f'<div class="ag-pred"><span class="ag-lab">Predicted age group</span>'
                    f'<b class="ag-big">{show_name(p["group"])}</b></div>'
                    f'<div class="ag-ring">{ring_html(p["conf"])}<span>Confidence</span></div></div></div>'
                    '<div class="ag-block"><p class="ag-title">Age group probability</p>'
                    f'{bars_html(ordered, p["dist"], p["group"])}</div>'
                    f"{chips}"
                    f'<p class="ag-foot">Model: {engine}, {photo_ctx["elapsed"]:.1f} s</p></div>',
                    unsafe_allow_html=True,
                )
                if use_df and not photo_ctx["df_hit"]:
                    st.markdown(
                        '<div class="ag-hint">DeepFace could not read these faces, so only the YOLOv8 result is shown.</div>',
                        unsafe_allow_html=True,
                    )
                elif p["conf"] < 0.4:
                    st.markdown(
                        '<div class="ag-hint">Confidence is low for this face. A clearer, front-facing photo '
                        "usually improves the result.</div>",
                        unsafe_allow_html=True,
                    )
                buf = io.BytesIO()
                photo_ctx["annotated"].save(buf, format="PNG")
                d1, d2 = st.columns(2, gap="small")
                with d1:
                    st.download_button(
                        "Download result", data=buf.getvalue(), file_name="agesense-result.png",
                        mime="image/png", key="photo_dl",
                    )
                with d2:
                    st.button("Analyze another", on_click=reset_photo, key="again_photo")

        elif mode == "video" and video_ctx is not None and video_ctx["ready"]:
            vres = video_ctx["res"]
            s = vres["summary"]
            total = s["people"]
            if total == 0:
                st.markdown(
                    '<div class="ag-result"><div class="ag-rhead"><b>Analysis result</b>'
                    '<span class="ag-status idle"><i></i>No people found</span></div>'
                    '<p class="ag-empty-text">Try a clearer clip, or lower Minimum confidence in Settings.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                dist = {k: v / total for k, v in s["groups"].items()}
                winner = max(s["groups"], key=s["groups"].get)
                chips = ""
                if s["genders"]:
                    chips = '<div class="ag-chips">' + "".join(
                        f"<span>{g}: {c}</span>" for g, c in sorted(s["genders"].items())
                    ) + "</div>"
                note = f'Processed {s["seconds"]:.0f} seconds'
                if s["trimmed"]:
                    note += f", only the first {MAX_SECONDS} seconds were used"
                engine = "YOLOv8 and DeepFace" if s["df_used"] else "YOLOv8 only"
                st.markdown(
                    '<div class="ag-result"><div class="ag-rhead"><b>Analysis result</b>'
                    '<span class="ag-status"><i></i>Completed</span></div>'
                    '<div class="ag-block">'
                    f'<p class="ag-title">About {total} {"person" if total == 1 else "people"} found</p>'
                    f'{bars_html(ordered, dist, winner)}</div>'
                    f"{chips}"
                    f'<p class="ag-foot">{note}. Model: {engine}</p></div>',
                    unsafe_allow_html=True,
                )
                if use_df and not s["df_used"]:
                    st.markdown(
                        '<div class="ag-hint">DeepFace could not read these faces, so only the YOLOv8 result is shown.</div>',
                        unsafe_allow_html=True,
                    )
            d1, d2 = st.columns(2, gap="small")
            with d1:
                st.download_button(
                    "Download video", data=vres["data"], file_name="agesense-result.mp4",
                    mime="video/mp4", key="video_dl",
                )
            with d2:
                st.button("Analyze another", on_click=reset_video, key="again_video")

        else:
            what = "photo" if mode == "photo" else "video"
            st.markdown(
                '<div class="ag-result"><div class="ag-rhead"><b>Analysis result</b>'
                f'<span class="ag-status idle"><i></i>Waiting for a {what}</span></div>'
                '<p class="ag-empty-text">Add a photo or a short video and the predicted age group, '
                "confidence and gender will appear here.</p></div>",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------
with tab_how:
    steps = [
        ("Add a photo or video", "Upload a JPG, PNG or WebP photo, or a video clip of up to 20 seconds."),
        ("Find the faces", "A YOLOv8 model trained for this project draws a box around every face and makes its own age group guess."),
        ("Estimate age and gender", "DeepFace looks at each face and estimates an age in years and a gender. The age is turned into a probability for every age group."),
        ("Blend and decide", "The two results are blended. DeepFace leads, and the YOLOv8 vote settles close calls near the edge of an age group. The winning group is the prediction, and its share of the score is the confidence."),
    ]
    cards = "".join(
        f'<div class="ag-step"><div class="ag-num">{i}</div><b>{t}</b><span>{d}</span></div>'
        for i, (t, d) in enumerate(steps, 1)
    )
    st.markdown(f'<div class="ag-steps">{cards}</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="ag-card"><div class="ag-chead"><b>Videos</b></div>'
        '<p class="ag-fine" style="margin-top:0">Each person is followed from frame to frame, and DeepFace checks them a few '
        "times along the way. Every person then keeps one steady age group and gender for the whole video, instead of a "
        "label that flickers.</p></div>"
        '<div class="ag-card"><div class="ag-chead"><b>Reading the results</b></div>'
        '<p class="ag-fine" style="margin-top:0">Age from a face is an estimate, not a fact. Neighbouring groups, such as 31-40 '
        "and 41-50, are the most commonly mixed up. Confidence is the model's share of the evidence for the chosen group, "
        "so it is not a guarantee that the group is right.</p></div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
with tab_model:
    metrics = get_metrics(model)
    if metrics:
        cards = "".join(f'<div class="ag-metric"><span>{label}</span><b>{value:.2f}</b></div>' for label, value in metrics)
        st.markdown(f'<div class="ag-metrics">{cards}</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="ag-fine" style="margin:0 0 1.2rem 0">These scores describe the YOLOv8 detector on validation data, '
        "at its best training epoch. DeepFace uses its own pre-trained models, which were not retrained here.</p>",
        unsafe_allow_html=True,
    )
    results_img = find_image("results.png", "results__1_.png", "results (1).png")
    cm_img = find_image("confusion_matrix.png")
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        if results_img:
            st.markdown(
                '<div class="ag-card"><div class="ag-chead"><b>Training results</b>'
                "<span>Loss goes down, scores go up</span></div>"
                f'<div class="ag-plot"><img src="{file_data_uri(str(results_img))}"></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("results.png was not found in the app folder.")
    with c2:
        if cm_img:
            st.markdown(
                '<div class="ag-card"><div class="ag-chead"><b>Confusion matrix</b>'
                "<span>Columns are real, rows are predicted</span></div>"
                f'<div class="ag-plot"><img src="{file_data_uri(str(cm_img))}"></div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("confusion_matrix.png was not found in the app folder.")

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
with tab_about:
    legend = "".join(f'<span style="background:{color_map[n]}">{show_name(n)}</span>' for n in ordered)
    st.markdown(
        '<div class="ag-card"><div class="ag-chead"><b>About AgeSense</b></div><div class="ag-meta">'
        "<div><span>Project</span><b>BSCS Final Year Project</b></div>"
        "<div><span>Created by</span><b>Areeba Luqman and Mubashira Shahid</b></div>"
        "<div><span>Built with</span><b>YOLOv8 (Ultralytics), DeepFace and Streamlit</b></div>"
        "<div><span>Privacy</span><b>Photos are processed in memory and are not saved. Videos are written to a temporary "
        "file and deleted as soon as processing ends.</b></div>"
        "<div><span>Limits</span><b>Age and gender are estimated from how a face looks. They can be wrong, "
        "so treat them as a guess.</b></div>"
        f'<div><span>Age groups</span><div class="ag-legend">{legend}</div></div>'
        "</div></div>",
        unsafe_allow_html=True,
    )

st.markdown('<p class="ag-footer">AgeSense, a BSCS Final Year Project</p>', unsafe_allow_html=True)
