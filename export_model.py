import torch
from model import CRNN

# Load trained model
model = CRNN()
model.load_state_dict(torch.load("crnn_final.pth", map_location="cpu"))
model.eval()

# Dummy input (same size as training images, e.g. 1x1x28x28)
dummy_input = torch.randn(1, 1, 28, 28)

# ✅ Export to TorchScript (for PyTorch Mobile)
traced_model = torch.jit.trace(model, dummy_input)
traced_model.save("crnn_android.pt")
print("✅ Saved TorchScript model as crnn_android.pt")

# (Optional) Export to ONNX
# torch.onnx.export(model, dummy_input, "crnn_android.onnx", opset_version=11)
# print("✅ Saved ONNX model as crnn_android.onnx")
