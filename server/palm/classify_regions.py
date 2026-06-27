"""
Region-constrained, globally-assigned line classification - a more robust
replacement for classification.py:classify_lines() on real phone photos.

The original picks, for each of heart/head/life, the candidate whose 24-dim
feature is nearest to a pre-trained cluster center. On noisy captures that lets
a stray fragment win, or assigns the same line to multiple slots. This version:
  1. dedups candidates that connect the same endpoints (near-identical paths),
  2. gates each line to its anatomically plausible palm region (derived from the
     hand landmarks),
  3. picks the distinct (heart, head, life) triple with minimum total distance
     (global assignment), instead of greedily filling one slot at a time.

Ported from the validated TS implementation (app/src/lib/palmistry/
classifyWithRegions.ts + group.ts dedupeLinesByEndpoints). Coordinates are in
the 256px warped-flipped detection space; landmarks must be given in that same
space (detect on warped_mini, NOT flipped back).
"""
import numpy as np

from .classification import extract_feature, get_cluster_centers


def dedupe_lines_by_endpoints(lines):
    """Keep the longest candidate per (start,end) endpoint pair."""
    best = {}
    for line in lines:
        a = (line[0][0], line[0][1])
        b = (line[-1][0], line[-1][1])
        pair = (a, b) if a <= b else (b, a)
        if pair not in best or len(line) > len(best[pair]):
            best[pair] = line
    return list(best.values())


def _bbox(line):
    ys = [p[0] for p in line]
    xs = [p[1] for p in line]
    return {
        "minX": min(xs), "maxX": max(xs),
        "minY": min(ys), "maxY": max(ys),
        "cx": sum(xs) / len(xs), "cy": sum(ys) / len(ys),
    }


def _anchors(lm_px):
    """lm_px: list of (x, y) pixel coords for the 21 landmarks."""
    finger_base_y = (lm_px[5][1] + lm_px[9][1] + lm_px[13][1] + lm_px[17][1]) / 4
    wrist_y = lm_px[0][1]
    palm_h = wrist_y - finger_base_y
    if palm_h <= 0:
        return None
    return {
        "fingerBaseY": finger_base_y,
        "wristY": wrist_y,
        "palmH": palm_h,
        "midX": lm_px[9][0],
        "thumbOnLeft": lm_px[2][0] < lm_px[9][0],
    }


def _in_region(i, bb, a, w, h):
    top = a["fingerBaseY"]
    ph = a["palmH"]
    span_x = bb["maxX"] - bb["minX"]
    span_y = bb["maxY"] - bb["minY"]
    if i == 0:  # heart: upper horizontal band
        return top - 0.1 * ph <= bb["cy"] <= top + 0.5 * ph and span_x >= 0.1 * w
    if i == 1:  # head: middle horizontal band
        return top + 0.25 * ph <= bb["cy"] <= top + 0.85 * ph and span_x >= 0.1 * w
    # life: thumb side, curving down toward the wrist
    on_thumb = bb["cx"] <= a["midX"] if a["thumbOnLeft"] else bb["cx"] >= a["midX"]
    return on_thumb and top + 0.1 * ph <= bb["cy"] <= a["wristY"] + 0.05 * ph and span_y >= 0.12 * h


SHORTLIST = 12


def classify_lines_with_regions(lines, lm_px, image_h, image_w, centers=None):
    """Returns [heart_line, head_line, life_line], each a line or None."""
    if centers is None:
        centers = get_cluster_centers()
    if not lines:
        return [None, None, None]

    anchors = _anchors(lm_px) if lm_px is not None else None
    features = [extract_feature(line, image_h, image_w) for line in lines]
    bboxes = [_bbox(line) for line in lines]

    # per-slot distance-sorted shortlist of eligible candidate indices
    slots = []
    for i in range(3):
        center = centers[i]
        eligible = [
            (j, float(np.linalg.norm(features[j] - center)))
            for j in range(len(lines))
            if anchors is None or _in_region(i, bboxes[j], anchors, image_w, image_h)
        ]
        if not eligible:  # region excluded everything -> fall back to all
            eligible = [(j, float(np.linalg.norm(features[j] - center))) for j in range(len(lines))]
        eligible.sort(key=lambda t: t[1])
        slots.append(eligible[:SHORTLIST])

    # global assignment: distinct (heart, head, life) minimizing total distance
    best_cost = float("inf")
    best = [None, None, None]
    for ja, ca in slots[0]:
        for jb, cb in slots[1]:
            if jb == ja:
                continue
            for jc, cc in slots[2]:
                if jc == ja or jc == jb:
                    continue
                if ca + cb + cc < best_cost:
                    best_cost = ca + cb + cc
                    best = [ja, jb, jc]

    if best_cost == float("inf"):  # fewer than 3 distinct candidates: greedy
        used = set()
        for i in range(3):
            for j, _ in slots[i]:
                if j not in used:
                    best[i] = j
                    used.add(j)
                    break

    return [lines[j] if j is not None else None for j in best]
