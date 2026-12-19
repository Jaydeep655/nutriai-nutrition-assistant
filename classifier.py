"""Food-101 image classifier (quantized ViT on ONNX Runtime)."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_DIR = Path(__file__).parent / "model"
LABELS = json.loads((MODEL_DIR / "labels.json").read_text())
_opts = ort.SessionOptions()
_opts.intra_op_num_threads = 2
# Lower memory use so the app fits on small servers
_opts.enable_cpu_mem_arena = False
_opts.enable_mem_pattern = False
_opts.add_session_config_entry("session.disable_prepacking", "1")
_session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), _opts, providers=["CPUExecutionProvider"])


def classify(image: Image.Image, top_k=3):
    """Return [(label, probability)], best first."""
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(image, dtype=np.float32) / 255 - 0.5) / 0.5
    logits = _session.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return [(LABELS[i], float(probs[i])) for i in probs.argsort()[::-1][:top_k]]
