"""
Server-side palm-line detection, faithful to the original yeonsumia/palmistry
pipeline (rectification -> remove_background -> UNet detection -> skeletonize ->
group/classify -> measurement with colored line drawing).

Runs the ORIGINAL Python code (server/palm/) at full fidelity - real OpenCV,
real scikit-image skeletonize, the real classification graph algorithm - which
is the accuracy win over the on-device JS reimplementation. The only deviation
from the upstream code is that mediapipe's legacy `mp.solutions.hands` API
(absent in mediapipe 0.10.35) is replaced by the new Tasks API HandLandmarker;
the landmark indices, homography target points, and measurement formulas are
unchanged.

POST /cv  {image: <base64 jpeg/png>}  ->
  { ok, stage, image_b64?, lengths? }
"""
import base64
import io
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize
from fastapi import FastAPI
from pydantic import BaseModel

import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from palm.model import UNet
from palm.classification import group, classify_lines, get_cluster_centers
from palm.classify_regions import dedupe_lines_by_endpoints, classify_lines_with_regions

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "palm", "checkpoint_aug_epoch70.pth")
TASK = os.path.join(HERE, "hand_landmarker.task")
RESIZE = 256

# Homography target landmark positions (normalized), copied verbatim from
# rectification.py - the canonical hand pose the detected landmarks are warped to.
PTS_TARGET_NORMALIZED = np.float32([
    [1 - 0.48203104734420776, 0.9063420295715332],
    [1 - 0.6043621301651001, 0.8119394183158875],
    [1 - 0.6763232946395874, 0.6790258884429932],
    [1 - 0.7340714335441589, 0.5716733932495117],
    [1 - 0.7896472215652466, 0.5098430514335632],
    [1 - 0.5655680298805237, 0.5117031931877136],
    [1 - 0.5979393720626831, 0.36575648188591003],
    [1 - 0.6135331392288208, 0.2713503837585449],
    [1 - 0.6196483373641968, 0.19251111149787903],
    [1 - 0.4928809702396393, 0.4982593059539795],
    [1 - 0.4899863600730896, 0.3213786780834198],
    [1 - 0.4894656836986542, 0.21283167600631714],
    [1 - 0.48334982991218567, 0.12900274991989136],
    [1 - 0.4258815348148346, 0.5180916786193848],
    [1 - 0.4033462107181549, 0.3581996262073517],
    [1 - 0.3938145041465759, 0.2616880536079407],
    [1 - 0.38608720898628235, 0.1775170862674713],
    [1 - 0.36368662118911743, 0.5642163157463074],
    [1 - 0.33553171157836914, 0.44737303256988525],
    [1 - 0.3209102153778076, 0.3749568462371826],
    [1 - 0.31213682889938354, 0.3026996850967407],
])

app = FastAPI()

print("loading UNet...")
net = UNet(n_channels=3, n_classes=1)
net.load_state_dict(torch.load(CKPT, map_location=torch.device("cpu")))
net.eval()

print("loading HandLandmarker...")
# Pass the model as a byte buffer rather than a path: mediapipe's native loader
# can't open files under a non-ASCII path (the project dir contains Japanese
# characters), but Python reads the bytes fine.
with open(TASK, "rb") as f:
    _task_bytes = f.read()
_landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=_task_bytes),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
)

# Warm up: run one dummy inference through UNet + landmarker so the first real
# request doesn't pay torch/mediapipe lazy-init cost.
print("warming up...")
with torch.no_grad():
    net(torch.zeros(1, 3, RESIZE, RESIZE, dtype=torch.float32))
_landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((RESIZE, RESIZE, 3), np.uint8)))
print("ready.")


def detect_landmarks(bgr):
    """21 hand landmarks (normalized x,y) on a BGR image, or None."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = _landmarker.detect(mp_image)
    if not res.hand_landmarks:
        return None
    return res.hand_landmarks[0]


def remove_background(img):
    """In-memory port of tools.py:remove_background()."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 80], dtype="uint8")
    upper = np.array([50, 255, 255], dtype="uint8")
    mask = cv2.inRange(hsv, lower, upper)
    result = cv2.bitwise_and(img, img, mask=mask)
    _, g, _ = cv2.split(result)
    _, mask2 = cv2.threshold(g.copy(), 10, 255, 1)  # THRESH_BINARY_INV
    out = img.copy()
    out[mask2 == 255] = 255
    return out


def warp(image_flipped):
    """rectification.py:warp_image() - detect landmarks, homography to canonical
    pose, warpPerspective. `image_flipped` is already cv2.flip(img, 1)."""
    h, w, _ = image_flipped.shape
    lm = detect_landmarks(image_flipped)
    if lm is None:
        return None
    pts = np.float32([[lm[i].x * w, lm[i].y * h] for i in range(21)])
    pts_target = np.float32([[x * w, y * h] for x, y in PTS_TARGET_NORMALIZED])
    M, _ = cv2.findHomography(pts, pts_target, cv2.RANSAC, 5.0)
    return cv2.warpPerspective(image_flipped, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def detect_lines(warped_clean_mini_bgr):
    """detection.py:detect() in-memory -> 2D binary line mask (0/1, RESIZE)."""
    pil = Image.fromarray(cv2.cvtColor(warped_clean_mini_bgr, cv2.COLOR_BGR2RGB))
    arr = np.asarray(pil.resize((RESIZE, RESIZE), resample=Image.NEAREST)) / 255
    t = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).permute(0, 3, 1, 2)
    with torch.no_grad():
        pred = net(t).squeeze(0)  # [1, H, W] logits
    mask = (pred[0].cpu().numpy() > 0.03).astype(np.uint8)  # detection.py threshold
    return mask


def classify(mask, lm_px):
    """skeletonize + group + region-constrained global-assignment classification.
    `lm_px`: 21 landmark (x,y) pixel coords in the same warped-flipped 256 space
    as `mask`, used to gate each line to its anatomical region. Falls back to the
    original nearest-cluster classify_lines when the region version can't fill 3
    distinct lines (so we never regress to "no lines" vs. upstream). Reimplemented
    skeletonize call (2D binary) to avoid the upstream bool/cvtColor issue."""
    skel = skeletonize(mask > 0).astype(np.uint8)  # 0/1, 2D
    candidates = dedupe_lines_by_endpoints(group(skel))
    result = classify_lines_with_regions(candidates, lm_px, RESIZE, RESIZE)
    used_fallback = False
    if None in result:
        result = classify_lines(get_cluster_centers(), candidates, RESIZE, RESIZE)
        used_fallback = True
    n_ok = sum(1 for r in result if r is not None)
    print(f"[cv] candidates={len(candidates)} classified={n_ok} fallback={used_fallback} lm={'yes' if lm_px else 'no'}")
    return result


DISPLAY_SIZE = 768


def _display_image(warped_bgr):
    """High-res color display version of the warped hand (lines drawn separately)."""
    disp = cv2.resize(warped_bgr, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))


def measure_and_draw(warped_bgr, warped_mini_bgr, lines):
    """measurement.py:measure() - thresholds + long/short verdicts computed in
    the faithful 256px space, but the colored lines are drawn on a higher-res
    (DISPLAY_SIZE) copy of the warped hand so the result image isn't blurry.
    Line coordinates (256 space) are scaled up by DISPLAY_SIZE/256 for drawing.
    Returns (pil_image, lengths) or (display_image, None) when 3 lines weren't found."""
    im = _display_image(warped_bgr)
    if (None in lines) or (len(lines) < 3):
        return im, None

    h, w, _ = warped_mini_bgr.shape  # 256 x 256 (threshold space)
    lm = detect_landmarks(cv2.flip(warped_mini_bgr, 1))  # measurement flips back
    if lm is None:
        return im, None

    zero, one = lm[0].y, lm[1].y
    five, nine, thirteen = lm[5].x, lm[9].x, lm[13].x
    heart_thres_x = w * (1 - (nine + (five - nine) * 2 / 5))
    head_thres_x = w * (1 - (thirteen + (nine - thirteen) / 3))
    life_thres_y = h * (one + (zero - one) / 3)

    heart, head, life = lines[0], lines[1], lines[2]
    heart_pts = [tuple(reversed(l[:2])) for l in heart]  # (x, y) in 256 space
    head_pts = [tuple(reversed(l[:2])) for l in head]
    life_pts = [tuple(reversed(l[:2])) for l in life]

    heart_len = "long" if heart_pts[0][0] < heart_thres_x else "short"
    head_len = "long" if head_pts[-1][0] > head_thres_x else "short"
    life_len = "long" if life_pts[-1][1] > life_thres_y else "short"

    s = DISPLAY_SIZE / w
    scale = lambda pts: [(x * s, y * s) for x, y in pts]
    width = max(3, round(3 * s))
    draw = ImageDraw.Draw(im)
    draw.line(scale(heart_pts), fill="red", width=width)
    draw.line(scale(head_pts), fill="green", width=width)
    draw.line(scale(life_pts), fill="blue", width=width)

    return im, {"heart": heart_len, "head": head_len, "life": life_len}


def to_b64_png(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class CvRequest(BaseModel):
    image: str  # base64 (no data: prefix)
    # UNet-input downscale: "nearest" (faithful to upstream) or "area" (cleaner
    # downsample). Exposed for A/B accuracy measurement.
    resize: str = "nearest"
    debug: bool = False  # include candidate/skeleton diagnostics in the response


@app.post("/cv")
def cv(req: CvRequest):
    raw = base64.b64decode(req.image)
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "stage": "bad_image"}

    flipped = cv2.flip(img, 1)
    warped = warp(flipped)
    if warped is None:
        return {"ok": False, "stage": "no_hand"}

    interp = cv2.INTER_AREA if req.resize == "area" else cv2.INTER_NEAREST
    warped_clean = remove_background(warped)
    warped_mini = cv2.resize(warped, (RESIZE, RESIZE), interpolation=cv2.INTER_NEAREST)
    warped_clean_mini = cv2.resize(warped_clean, (RESIZE, RESIZE), interpolation=interp)

    # landmarks in the warped-flipped 256 space (same space as the line mask),
    # used to gate classification to each line's anatomical region.
    lm_warped = detect_landmarks(warped_mini)
    lm_px = (
        [(lm.x * RESIZE, lm.y * RESIZE) for lm in lm_warped] if lm_warped is not None else None
    )

    mask = detect_lines(warped_clean_mini)
    lines = classify(mask, lm_px)
    im, lengths = measure_and_draw(warped, warped_mini, lines)

    dbg = {}
    if req.debug:
        skel = skeletonize(mask > 0).astype(np.uint8)
        dbg = {
            "skeleton_px": int(skel.sum()),
            "candidates": len(dedupe_lines_by_endpoints(group(skel))),
            "classified": sum(1 for x in lines if x is not None),
        }

    if lengths is None:
        return {"ok": False, "stage": "no_lines", "image_b64": to_b64_png(im), **dbg}
    return {"ok": True, "stage": "full", "image_b64": to_b64_png(im), "lengths": lengths, **dbg}


@app.get("/health")
def health():
    return {"ok": True}
