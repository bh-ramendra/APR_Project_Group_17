# dataset.py
import os
import torch
from torch.utils.data import Dataset
from utils import load_image_gray, text_to_labels  # <-- import from utils

class SimpleImageDataset(Dataset):
    """
    Dataset expecting pairs of .png and .txt files.
    Example:
        00001.png
        00001.txt  (contains: "A" or "hello")
    """

    def __init__(self, root):
        super().__init__()
        self.root = root
        self.samples = []

        for fname in sorted(os.listdir(root)):
            if fname.lower().endswith(".png"):
                txt_path = os.path.join(root, os.path.splitext(fname)[0] + ".txt")
                if os.path.exists(txt_path):
                    self.samples.append((os.path.join(root, fname), txt_path))

        if not self.samples:
            raise RuntimeError(f"No valid image/txt pairs found in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, txt_path = self.samples[idx]
        image = load_image_gray(img_path)

        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        # Convert list of indices -> tensor
        label_indices = text_to_labels(text)
        label_tensor = torch.tensor(label_indices, dtype=torch.long)

        return image, label_tensor, text


def collate_fn(batch):
    """
    Custom collate function for variable-length sequences.
    Returns:
        imgs_padded, labels_concat, label_lens, seq_lens, texts
    """
    images, label_tensors, texts = zip(*batch)
    batch_size = len(images)

    # Concatenate all labels into one flat tensor for CTC
    label_lens = torch.tensor([len(l) for l in label_tensors], dtype=torch.long)
    labels_concat = torch.cat(label_tensors)

    # Pad images to same width
    max_w = max(img.shape[-1] for img in images)
    imgs_padded = torch.zeros(batch_size, 1, 32, max_w)
    for i, img in enumerate(images):
        if img.ndim == 2:
            img = img.unsqueeze(0)  # ensure (1, H, W)
        _, _, w = img.shape
        imgs_padded[i, :, :, :w] = img

    # Input lengths (after conv downsampling: roughly width // 4)
    seq_lens = torch.full((batch_size,), max_w // 4, dtype=torch.long)

    return imgs_padded, labels_concat, label_lens, seq_lens, texts
