import sys
import importlib.util
import numpy as np
import json

sys.path.insert(0, "mp_stub")

CODE_DIR = r"C:\Users\minak\AppData\Local\Temp\palmistry\code"
spec = importlib.util.spec_from_file_location("classification", CODE_DIR + r"\classification.py")
classification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(classification)

skel = np.load("skeleton_python.npy")  # uint8 0/1, 256x256 (from skeletonize_ref.py)
height, width = skel.shape

print("skeleton foreground px:", int(skel.sum()))

lines = classification.group(skel)
print("candidate lines found (Python):", len(lines))

lengths = sorted([len(l) for l in lines], reverse=True)
print("line lengths (Python, top 10):", lengths[:10])

centers = classification.get_cluster_centers()
classified = classification.classify_lines(centers, lines, height, width)

print("\n--- classified lines (Python) ---")
for i, name in enumerate(["heart", "head", "life"]):
    line = classified[i]
    if line is None:
        print(f"{name}: None")
    else:
        feature = classification.extract_feature(line, height, width)
        print(f"{name}: length={len(line)} first={line[0][:2]} last={line[-1][:2]}")
        print(f"  feature={[round(float(v), 4) for v in feature]}")

# dump for cross-checking against the TS port
out = {
    "candidateLineCount": len(lines),
    "lineLengths": lengths,
    "classified": [
        None
        if classified[i] is None
        else {
            "length": len(classified[i]),
            "first": [int(v) for v in classified[i][0][:2]],
            "last": [int(v) for v in classified[i][-1][:2]],
            "feature": [round(float(v), 6) for v in classification.extract_feature(classified[i], height, width)],
        }
        for i in range(3)
    ],
}
json.dump(out, open("classification_python_result.json", "w"), indent=2)
print("\nWrote classification_python_result.json")
