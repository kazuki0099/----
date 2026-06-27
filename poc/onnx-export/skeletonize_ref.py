import numpy as np
import cv2
from PIL import Image
import torch
from skimage.morphology import skeletonize

from model import UNet

RESIZE = 256

net = UNet(n_channels=3, n_classes=1)
net.load_state_dict(torch.load("checkpoint_aug_epoch70.pth", map_location=torch.device("cpu")))
net.eval()

pil_img = Image.open("hand1.jpg").convert("RGB")
img = np.asarray(pil_img.resize((RESIZE, RESIZE), resample=Image.NEAREST)) / 255
tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).permute(0, 3, 1, 2)

with torch.no_grad():
    pred = net(tensor).squeeze(0)

# replicate detection.py's exact post-processing (threshold 0.03, replicate to 3ch, *255, save as PNG)
mask = torch.Tensor(np.apply_along_axis(lambda x: [1, 1, 1] if x > 0.03 else [0, 0, 0], 0, pred.cpu().detach()))
palm_lines = (mask.permute((1, 2, 0)).numpy() * 255).astype(np.uint8)
Image.fromarray(palm_lines).save("palm_lines.png")

# replicate classification.py:355-359
palmline_img = cv2.imread("palm_lines.png")
print("palmline_img dtype/shape:", palmline_img.dtype, palmline_img.shape, "unique:", np.unique(palmline_img))
raw_skel = skeletonize(palmline_img)
print("raw skeletonize() output dtype/shape:", raw_skel.dtype, raw_skel.shape, "unique:", np.unique(raw_skel))

# NOTE: classification.py:359 calls cv2.cvtColor(skeletonize(palmline_img), cv2.COLOR_BGR2GRAY)
# directly on the boolean ndarray returned by skimage.morphology.skeletonize(). With the
# currently pip-installable versions (skimage 0.26.0 / opencv-python-headless 4.13.0; no
# versions are pinned in code/requirements.txt), this raises:
#   cv2.error: ... Overload resolution failed: src data type = bool is not supported
# i.e. the original repo code as committed does NOT run as-is against current dependency
# versions. We cast to uint8*255 here (the only reasonable fix) purely to obtain a reference
# skeleton for the JS-port comparison; this is a real, code-observed compatibility gap,
# not a speculative one.
skel_img = cv2.cvtColor((raw_skel.astype(np.uint8) * 255), cv2.COLOR_BGR2GRAY)

skel_bin = (skel_img > 0).astype(np.uint8)
print("skeleton foreground pixel count:", skel_bin.sum(), "/", skel_bin.size)
Image.fromarray((skel_bin * 255).astype(np.uint8)).save("skeleton_python.png")
np.save("skeleton_python.npy", skel_bin)
np.save("palm_lines_mask.npy", (palm_lines[:, :, 0] > 0).astype(np.uint8))
