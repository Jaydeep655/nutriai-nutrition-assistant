"""Convert nateraw/food (ViT fine-tuned on Food-101) to a small int8 ONNX model in ./model.

The quantized model needs about a quarter of the memory, so the app fits on free hosting.
Needs: transformers, torch, onnx, onnxruntime.
"""
import json
import os

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForImageClassification

os.makedirs("model", exist_ok=True)
vit = AutoModelForImageClassification.from_pretrained("nateraw/food", attn_implementation="eager").eval()


class Logits(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        return self.m(pixel_values=pixel_values).logits


torch.onnx.export(Logits(vit), torch.zeros(1, 3, 224, 224), "fp32.onnx", input_names=["pixel_values"],
                  output_names=["logits"], dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
                  opset_version=17)
# MatMul only: dynamic quantization of the patch-embedding Conv costs accuracy
quantize_dynamic("fp32.onnx", "model/model.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
os.remove("fp32.onnx")
json.dump([vit.config.id2label[i] for i in range(vit.config.num_labels)], open("model/labels.json", "w"))
