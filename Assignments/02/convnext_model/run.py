"""UPAR 2027 Track 1 - Pedestrian Attribute Recognition.
Codabench entry point: ConvNeXt-Tiny, flip averaging, per-attribute thresholds.
Needs only torch / torchvision / numpy / Pillow (all in the evaluation image)."""
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
H, W = 256, 128
BATCH_SIZE = 128

_model = None
_dev = None
_bias = None
_pool = ThreadPoolExecutor(max_workers=16)
_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_seen = 0
_t0 = None


def load_model():
    global _model, _dev, _bias, _mean, _std
    _dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = torchvision.models.convnext_tiny(weights=None)
    m.classifier[2] = nn.Linear(m.classifier[2].in_features, 40)
    sd = torch.load(os.path.join(HERE, "weights.pt"), map_location="cpu", weights_only=True)
    m.load_state_dict({k: v.float() for k, v in sd.items()})
    m.eval().to(_dev)
    if _dev == "cuda":
        m = m.to(memory_format=torch.channels_last)
    _model = m

    thr = np.full(40, 0.5, dtype=np.float64)
    tpath = os.path.join(HERE, "thresholds.json")
    if os.path.exists(tpath):
        t = np.array(json.load(open(tpath)), dtype=np.float64)
        if t.shape == (40,):
            thr = np.clip(t, 0.05, 0.95)
    _bias = torch.tensor(np.log(thr / (1.0 - thr)), dtype=torch.float32, device=_dev)
    _mean = _mean.to(_dev)
    _std = _std.to(_dev)
    print(f"[run.py] model loaded on {_dev}", flush=True)


def _load(path):
    try:
        img = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)
    except Exception as e:  # never crash the whole run on one bad image
        print(f"[run.py] could not read {path}: {e}", flush=True)
        return np.full((H, W, 3), 128, dtype=np.uint8)


@torch.inference_mode()
def predict_batch(samples):
    global _seen, _t0
    if _model is None:
        load_model()
    if _t0 is None:
        _t0 = time.time()
    arrs = list(_pool.map(_load, [s["image_path"] for s in samples]))
    x = torch.from_numpy(np.stack(arrs)).to(_dev).permute(0, 3, 1, 2).float() / 255.0
    x = ((x - _mean) / _std).contiguous()
    if _dev == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(_dev == "cuda")):
        logits = _model(x).float() + _model(torch.flip(x, dims=[3])).float()
    logits = logits / 2.0
    probs = torch.sigmoid(logits - _bias)
    probs = torch.nan_to_num(probs, nan=0.5).clamp(0.0, 1.0)
    _seen += len(samples)
    if _seen % 2048 < len(samples):
        print(f"[run.py] {_seen} images, {time.time() - _t0:.1f}s", flush=True)
    return probs.cpu().numpy().tolist()
