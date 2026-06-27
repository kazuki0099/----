import time
import numpy as np
import torch
from PIL import Image

from model import UNet

RESIZE = 256
CKPT = "checkpoint_aug_epoch70.pth"
ONNX_PATH = "model.onnx"
SAMPLE_IMAGE = "hand1.jpg"


def load_model():
    net = UNet(n_channels=3, n_classes=1)
    net.load_state_dict(torch.load(CKPT, map_location=torch.device("cpu")))
    net.eval()
    return net


def load_input(path):
    pil_img = Image.open(path).convert("RGB")
    img = np.asarray(pil_img.resize((RESIZE, RESIZE), resample=Image.NEAREST)) / 255
    tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0).permute(0, 3, 1, 2)
    return tensor


def main():
    net = load_model()
    dummy = torch.zeros(1, 3, RESIZE, RESIZE, dtype=torch.float32)

    t0 = time.perf_counter()
    torch.onnx.export(
        net,
        dummy,
        ONNX_PATH,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamic_axes=None,  # fixed 256x256 input, matches detection.py resize_value
        dynamo=False,  # legacy TorchScript-based exporter: single-file .onnx (no external_data)
    )
    t1 = time.perf_counter()
    print(f"ONNX export time: {t1 - t0:.2f}s -> {ONNX_PATH}")

    # Numerical parity check: PyTorch vs exported ONNX (onnxruntime, CPU) on a real sample image.
    import onnxruntime as ort

    real_input = load_input(SAMPLE_IMAGE)

    with torch.no_grad():
        torch_out = net(real_input).numpy()

    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["output"], {"input": real_input.numpy()})[0]

    abs_diff = np.abs(torch_out - ort_out)
    print("torch_out shape:", torch_out.shape)
    print("max abs diff:", abs_diff.max())
    print("mean abs diff:", abs_diff.mean())
    print("allclose(atol=1e-4):", np.allclose(torch_out, ort_out, atol=1e-4))

    # Reproduce detection.py's post-processing threshold (0.03) and compare the resulting
    # binary masks between PyTorch and ONNX outputs to see if the parity holds after thresholding.
    torch_mask = (torch_out > 0.03).astype(np.uint8)
    ort_mask = (ort_out > 0.03).astype(np.uint8)
    mismatch = (torch_mask != ort_mask).sum()
    total = torch_mask.size
    print(f"post-threshold(0.03) mask mismatch: {mismatch}/{total} pixels ({100 * mismatch / total:.4f}%)")

    import os
    onnx_size = os.path.getsize(ONNX_PATH)
    pth_size = os.path.getsize(CKPT)
    print(f"checkpoint .pth size: {pth_size / 1024 / 1024:.2f} MB")
    print(f"exported .onnx size: {onnx_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
