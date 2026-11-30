#!/usr/bin/env python3
"""Synthetic THERMAL test pictures for web/thermal.js (plumbing tests, not real AI glasses).

    python tests/make_thermal.py --out /tmp/thermal

Writes, with expected results in expected.json:
  synth_{ai,regular}_iron.png        palette picture (iron), glasses box known      -> relative mode
  synth_{ai,regular}_flir.jpg        FLIR radiometric JPEG, raw 16-bit samples      -> absolute °C
  synth_ai_flirpng.jpg               FLIR radiometric JPEG, byte-swapped 16-bit PNG (FLIR ONE style)
  astro_{hot,cold}_whitehot.png      astronaut photo as a white-hot thermal picture; hot spot on the
                                     image-right hinge found from face landmarks    -> automatic glasses box
The synthetic scene: room 21 °C, face 33.5 °C, lenses 27 °C (glass blocks LWIR), frame 30.5 °C,
temples 31 °C, and for "ai" a compact 39 °C spot at the image-right hinge (electronics).
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

STOPS = {  # == web/thermal.js
    "iron": [[0, 0, 0, 0], [0.1, 32, 0, 90], [0.25, 120, 0, 150], [0.4, 190, 20, 120], [0.55, 230, 70, 40],
             [0.7, 250, 140, 0], [0.85, 255, 210, 40], [1, 255, 255, 255]],
    "whitehot": [[0, 0, 0, 0], [1, 255, 255, 255]],
}
# FLIR SC660 constants (as in the public sample); E=1 and distance 0 so the model inverts exactly
CAM = dict(R1=21106.77, B=1501.0, F=1.0, O=-7340, R2=0.012545258)


def lut(name):
    s = STOPS[name]
    out = np.zeros((256, 3), np.uint8)
    for i in range(256):
        t = i / 255
        k = 0
        while k < len(s) - 2 and t > s[k + 1][0]:
            k += 1
        t0, *a = s[k]; t1, *b = s[k + 1]
        u = min(1, max(0, (t - t0) / ((t1 - t0) or 1)))
        out[i] = [round(a[c] + (b[c] - a[c]) * u) for c in range(3)]
    return out


def render(T, name, lo, hi):
    k = np.clip(np.round((T - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    return lut(name)[k]


def scene(ai: bool, rng):
    H, W = 240, 320
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    T = 21 + 1.0 * y / H
    head = ((x - 160) / 70) ** 2 + ((y - 130) / 95) ** 2 <= 1
    T[head] = 33.5
    T += rng.normal(0, 0.12, T.shape).astype(np.float32)
    for x0 in (105, 170):                                   # lenses, then frame
        T[98:124, x0:x0 + 45] = 27.0
        T[96:98, x0 - 2:x0 + 47] = T[124:126, x0 - 2:x0 + 47] = 30.5
        T[96:126, x0 - 2:x0] = T[96:126, x0 + 45:x0 + 47] = 30.5
    T[103:105, 150:170] = 30.5                              # bridge
    T[103:106, 88:103] = 31.0; T[103:106, 217:232] = 31.0   # temples
    if ai:
        T += 8.0 * np.exp(-(((x - 217) ** 2 + (y - 104) ** 2) / (2 * 4.5 ** 2)))
    roi = {"x0": 85, "y0": 92, "x1": 235, "y1": 130}
    return T, roi


def temp_to_raw(T):
    c = CAM
    S = c["R1"] / (c["R2"] * (np.exp(c["B"] / (T + 273.15)) - c["F"])) - c["O"]
    return np.clip(np.round(S), 0, 65535).astype(np.uint16)


def flir_jpeg(T, visual_rgb, png_payload=False) -> bytes:
    h, w = T.shape
    raw = temp_to_raw(T)
    if png_payload:   # FLIR ONE: 16-bit greyscale PNG whose samples are byte-swapped
        sw = ((raw & 0xFF) << 8) | (raw >> 8)
        buf = io.BytesIO(); Image.fromarray(sw.astype(np.uint16)).save(buf, format="PNG"); payload = buf.getvalue()
    else:
        payload = raw.astype("<u2").tobytes()
    rawrec = struct.pack("<HHH", 2, w, h) + bytes(26) + payload
    cam = bytearray(0x320)
    struct.pack_into("<H", cam, 0, 2)
    for off, v in ((0x20, 1.0), (0x24, 0.0), (0x28, 293.15), (0x2C, 293.15), (0x30, 293.15), (0x34, 1.0), (0x3C, 0.5),
                   (0x58, CAM["R1"]), (0x5C, CAM["B"]), (0x60, CAM["F"]), (0x70, 0.006569), (0x74, 0.01262),
                   (0x78, -0.002276), (0x7C, -0.00667), (0x80, 1.9), (0x30C, CAM["R2"])):
        struct.pack_into("<f", cam, off, v)
    struct.pack_into("<i", cam, 0x308, CAM["O"])
    recs = [(0x01, rawrec), (0x20, bytes(cam))]
    header = bytearray(64)
    header[0:4] = b"FFF\0"; header[4:20] = b"aiglasses-test\0\0"
    struct.pack_into(">III", header, 20, 100, 64, len(recs))
    index, data, off = b"", b"", 64 + 32 * len(recs)
    for i, (typ, rec) in enumerate(recs):
        index += struct.pack(">HHIIIIIII", typ, 0, 100, i + 1, off + len(data), len(rec), 0, 0, 0)
        data += rec
    fff = bytes(header) + index + data
    chunks = [fff[i:i + 65000] for i in range(0, len(fff), 65000)]
    segs = b""
    for i, ch in enumerate(chunks):
        body = b"FLIR\0\x01" + bytes([i, len(chunks) - 1]) + ch
        segs += b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body
    buf = io.BytesIO(); Image.fromarray(visual_rgb).save(buf, format="JPEG", quality=90)
    jpg = buf.getvalue()
    return jpg[:2] + segs + jpg[2:]


def astronaut(hot: bool):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
    import glasses_features as gf
    from skimage import data
    rgb = np.asarray(Image.fromarray(data.astronaut()).resize((512, 512), Image.LANCZOS))
    with gf.FeatureExtractor() as fx:
        face = max(fx.extract_faces(rgb), key=lambda f: f["face_px"])
    lum = rgb.astype(np.float32).mean(2) / 255
    T = 20 + 14 * lum
    b = face["boxes"]["hinge_r"]
    cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
    if hot:
        y, x = np.mgrid[0:512, 0:512].astype(np.float32)
        s = 0.035 * face["face_px"]
        T = T + 10 * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2)))   # compact spot, +10 °C at the centre
    return render(T, "whitehot", 20, 44), {"spot": [float(cx), float(cy)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-astronaut", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    exp = {}
    for kind in ("ai", "regular"):
        T, roi = scene(kind == "ai", rng)
        vis = render(T, "iron", 20, 40)
        Image.fromarray(vis).save(args.out / f"synth_{kind}_iron.png")
        (args.out / f"synth_{kind}_flir.jpg").write_bytes(flir_jpeg(T, vis))
        exp[kind] = {"roi": roi, "max": float(T[roi["y0"]:roi["y1"], roi["x0"]:roi["x1"]].max()), "verdict": "HOT" if kind == "ai" else "NONE"}
        if kind == "ai":
            (args.out / "synth_ai_flirpng.jpg").write_bytes(flir_jpeg(T, vis, png_payload=True))
            np.save(args.out / "synth_ai_T.npy", T)
    if not args.no_astronaut:
        for hot in (True, False):
            img, info = astronaut(hot)
            Image.fromarray(img).save(args.out / f"astro_{'hot' if hot else 'cold'}_whitehot.png")
            exp[f"astro_{'hot' if hot else 'cold'}"] = info
    (args.out / "expected.json").write_text(json.dumps(exp, indent=1))
    print(f"thermal test pictures -> {args.out}")


if __name__ == "__main__":
    main()
