import argparse
import os
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from dataset import SimpleImageDataset, collate_fn
from model import CRNN


def train_loop(train_root, val_root=None, epochs=30, batch_size=16, device='cuda' if torch.cuda.is_available() else 'cpu'):
    print("🔹 Step 1: Loading dataset...")
    dataset = SimpleImageDataset(train_root)
    print("✅ Dataset loaded. Total samples:", len(dataset))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    print("✅ DataLoader created. Starting training...")
    model = CRNN().to(device)
    if os.path.exists("crnn_final.pth"):
        print("🔁 Loading existing trained model...")
        model.load_state_dict(torch.load("crnn_final.pth", map_location=device))
    else:
        print("🆕 Starting training from scratch...")
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    for epoch in range(epochs):
        print(f"🌀 Epoch {epoch+1}/{epochs} started...")
        model.train()
        total_loss = 0.0
        for i, (imgs, labels_concat, label_lens, seq_lens, texts) in enumerate(loader):
            print(f"   🔹 Loading batch {i+1}/{len(loader)} ...")
            imgs = imgs.to(device)
            labels_concat = labels_concat.to(device)
            optimizer.zero_grad()
            logits = model(imgs) # seq_len, B, nclass
            seq_len = logits.size(0)
            input_lengths = torch.full((logits.size(1),), seq_len, dtype=torch.long)
            loss = criterion(logits.log_softmax(2), labels_concat, input_lengths, label_lens)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{epochs} loss={avg:.4f}")
        # TODO: add validation and checkpointing
        torch.save(model.state_dict(), f"checkpoints/crnn_epoch_{epoch+1}.pth")
        print(f"Saved crnn_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train handwriting recognition model")
    parser.add_argument("--train_root", type=str, required=True, help="Path to training image+txt folder")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    args = parser.parse_args()

    train_loop(train_root=args.train_root, epochs=args.epochs)