# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Import character mapping from utils
from utils import char_to_idx

class CRNN(nn.Module):
    def __init__(self, img_h=32, n_channels=1, n_classes=None, hidden_size=256):
        """
        CRNN: small CNN -> Linear -> BiLSTM -> Classifier
        - img_h: expected image height (pixels)
        - n_channels: input image channels (1 for grayscale)
        - n_classes: number of output classes including blank (if None, computed from utils.char_to_idx)
        - hidden_size: hidden size for RNN
        """
        super().__init__()

        # If n_classes not provided, compute from char_to_idx mapping.
        # We reserve index 0 for the CTC blank token, so add +1.
        if n_classes is None:
            n_classes = len(char_to_idx) + 1

        self.img_h = img_h
        self.n_classes = n_classes
        self.hidden_size = hidden_size

        # CNN feature extractor
        self.conv = nn.Sequential(
            nn.Conv2d(n_channels, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,2)),               # /2 height, /2 width

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,2)),               # /4 height, /4 width

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1,2)),               # height unchanged, width/2

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((1,2)),               # height unchanged, width/2
        )

        # Calculate feature vector length after conv:
        # For typical img_h=32 and the pooling above, height reduces by factor 4 (2*2)
        # so feature_height = img_h // 4. Ensure integer:
        feat_h = max(1, img_h // 4)

        # Project conv features to RNN input size
        self.rnn_proj = nn.Sequential(
            nn.Linear(512 * feat_h, hidden_size),
            nn.ReLU(inplace=True),
        )

        # BiLSTM
        self.bi_lstm = nn.LSTM(hidden_size, hidden_size, num_layers=2, bidirectional=True, batch_first=True)

        # Classifier (hidden*2 because bidirectional)
        self.classifier = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, x):
        """
        x: (B, 1, H, W)
        returns: (seq_len, B, n_classes)  -- required shape for nn.CTCLoss
        """
        conv = self.conv(x)               # (B, C, H', W')
        b, c, h, w = conv.size()

        # reshape to sequence: treat width dimension as time
        # conv -> (B, W', C*H') then pass to rnn
        conv = conv.permute(0, 3, 1, 2).contiguous()   # (B, W', C, H')
        conv = conv.view(b, w, c * h)                 # (B, W', feat)

        # project features
        proj = self.rnn_proj(conv)                    # (B, W', hidden)

        # BiLSTM expects (B, seq_len, features)
        out, _ = self.bi_lstm(proj)                   # (B, W', hidden*2)

        logits = self.classifier(out)                 # (B, W', n_classes)

        # convert to (seq_len, B, n_classes) for CTC
        return logits.permute(1, 0, 2)
