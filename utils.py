# utils.py
import torch
import numpy as np
from PIL import Image
import string

# Define character set (A–Z, a–z, 0–9, and special characters)
CHARS = string.ascii_letters + string.digits + " .,;!?@#%&()[]{}+-=_/\\'\":<>|^~*"
char_to_idx = {c: i + 1 for i, c in enumerate(CHARS)}  # reserve 0 for CTC blank
idx_to_char = {i + 1: c for i, c in enumerate(CHARS)}

def text_to_labels(text):
    """Convert string into list of indices."""
    return [char_to_idx.get(c, 0) for c in text]  # unknowns map to 0

def labels_to_text(labels):
    """Convert list/tensor of indices back to text."""
    return "".join(idx_to_char.get(int(i), "") for i in labels if i != 0)

def load_image_gray(path, img_h=32):
    """
    Load grayscale image and resize height to 32.
    Returns tensor of shape (1, H, W)
    """
    img = Image.open(path).convert("L")  # grayscale
    w, h = img.size
    new_w = int(w * (img_h / h))
    img = img.resize((new_w, img_h))

    img_arr = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_arr)
    if tensor.ndim == 2:  # ensure shape (1, H, W)
        tensor = tensor.unsqueeze(0)
    return tensor
