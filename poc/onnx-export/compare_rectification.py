import sys
import os
import importlib.util
import numpy as np
import torch
import json

CODE_DIR = r"C:\Users\minak\AppData\Local\Temp\palmistry\code"
sys.path.insert(0, CODE_DIR)


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(CODE_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tools = load_module("tools")
model_mod = load_module("model")
detection = load_module("detection")
classification = load_module("classification")
import rectify_via_tasks_api as rectification

os.makedirs("cmp_results", exist_ok=True)

net = model_mod.UNet(n_channels=3, n_classes=1)
net.load_state_dict(torch.load("checkpoint_aug_epoch70.pth", map_location=torch.device("cpu")))
net.eval()


def run_pipeline(label, clean_path, mask_out_path):
    detection.detect(net, clean_path, mask_out_path, 256)
    import cv2
    palmline_img = cv2.imread(mask_out_path)
    from skimage.morphology import skeletonize
    raw_skel = skeletonize(palmline_img)
    skel_img = cv2.cvtColor((raw_skel.astype(np.uint8) * 255), cv2.COLOR_BGR2GRAY)
    skel_bin = (skel_img > 0).astype(np.uint8)

    lines = classification.group(skel_bin)
    centers = classification.get_cluster_centers()
    classified = classification.classify_lines(centers, lines, 256, 256)

    print(f"\n=== {label} ===")
    print("skeleton foreground px:", int(skel_bin.sum()))
    print("candidate lines found:", len(lines))
    lengths = sorted([len(l) for l in lines], reverse=True)
    print("line lengths (top 10):", lengths[:10])
    for i, name in enumerate(["heart", "head", "life"]):
        line = classified[i]
        print(f"  {name}: {'None' if line is None else f'length={len(line)} first={line[0][:2]} last={line[-1][:2]}'}")

    return {
        "label": label,
        "skeleton_px": int(skel_bin.sum()),
        "candidate_count": len(lines),
        "lengths": lengths,
        "classified": [None if classified[i] is None else len(classified[i]) for i in range(3)],
        "duplicate": classified[1] is not None and classified[2] is not None and classified[1] == classified[2],
    }


results = {}

# --- A. WITHOUT rectification: naive resize only (current app/ behavior) ---
tools.remove_background("hand1.jpg", "cmp_results/A_clean_full.jpg")
from PIL import Image
Image.open("cmp_results/A_clean_full.jpg").resize((256, 256), resample=Image.NEAREST).save("cmp_results/A_clean_mini.jpg")
results["A_no_rectification"] = run_pipeline("A: no rectification (naive resize)", "cmp_results/A_clean_mini.jpg", "cmp_results/A_mask.png")

# --- B. WITH rectification: real pipeline (warp -> remove_background -> resize) ---
warp_result = rectification.warp("hand1.jpg", "cmp_results/B_warped.jpg")
if warp_result is None:
    print("\n=== B: rectification FAILED (no hand detected) ===")
    results["B_with_rectification"] = None
else:
    tools.remove_background("cmp_results/B_warped.jpg", "cmp_results/B_clean_full.jpg")
    Image.open("cmp_results/B_clean_full.jpg").resize((256, 256), resample=Image.NEAREST).save("cmp_results/B_clean_mini.jpg")
    results["B_with_rectification"] = run_pipeline("B: WITH rectification (real pipeline)", "cmp_results/B_clean_mini.jpg", "cmp_results/B_mask.png")

json.dump(results, open("cmp_results/comparison.json", "w"), indent=2)
print("\nWrote cmp_results/comparison.json")
