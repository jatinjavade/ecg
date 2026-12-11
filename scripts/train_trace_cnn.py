"""Train a lightweight 2D U-Net CNN on synthetic ECG patches and export to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ECGTraceUNet(nn.Module):
    """Lightweight 3-level U-Net for ECG waveform segmentation."""

    def __init__(self, in_channels: int = 3, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base_ch)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base_ch, base_ch * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base_ch * 2, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.head(d1))


def _synth_ecg_patch(size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic 256x256 ECG patch (BGR) and binary ground-truth trace mask."""
    bg_val = random.randint(232, 255)
    img = np.full((size, size, 3), bg_val, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)

    # Optional grid (pink, red, green, or grey)
    if random.random() < 0.85:
        grid_style = random.choice(["pink", "red", "green", "grey"])
        step = random.choice([6, 8, 10])
        if grid_style == "pink":
            c_minor, c_major = (222, 222, 250), (175, 175, 242)
        elif grid_style == "red":
            c_minor, c_major = (210, 210, 245), (150, 150, 235)
        elif grid_style == "green":
            c_minor, c_major = (215, 240, 215), (165, 215, 165)
        else:
            c_minor, c_major = (220, 220, 220), (180, 180, 180)

        for x in range(0, size, step):
            col = c_major if (x // step) % 5 == 0 else c_minor
            cv2.line(img, (x, 0), (x, size - 1), col, 1)
        for y in range(0, size, step):
            col = c_major if (y // step) % 5 == 0 else c_minor
            cv2.line(img, (0, y), (size - 1, y), col, 1)

    # Draw 1-3 ECG waveform rows
    n_rows = random.randint(1, 3)
    ys_base = np.linspace(size * 0.2, size * 0.8, n_rows)
    for y0 in ys_base:
        xs = np.arange(0, size, dtype=np.float32)
        y = np.full_like(xs, y0)
        # Baseline wander
        y += random.uniform(1.0, 4.0) * np.sin(xs * random.uniform(0.02, 0.05) + random.uniform(0, 6.28))
        # QRS + P + T beats
        beat_period = random.uniform(55.0, 110.0)
        phase = random.uniform(0.0, beat_period)
        for bx in np.arange(phase, size, beat_period):
            amp = random.uniform(18.0, 42.0) * random.choice([1.0, -0.7])
            # P wave
            y -= (amp * 0.14) * np.exp(-0.5 * ((xs - (bx - 12)) / 3.5) ** 2)
            # Q dip
            y += (amp * 0.12) * np.exp(-0.5 * ((xs - (bx - 3)) / 1.2) ** 2)
            # R peak
            y -= amp * np.exp(-0.5 * ((xs - bx) / 1.5) ** 2)
            # S dip
            y += (amp * 0.22) * np.exp(-0.5 * ((xs - (bx + 3)) / 1.3) ** 2)
            # T wave
            y -= (amp * 0.25) * np.exp(-0.5 * ((xs - (bx + 18)) / 5.5) ** 2)

        pts = np.column_stack([xs, np.clip(y, 2, size - 3)]).astype(np.int32).reshape(-1, 1, 2)
        ink = random.randint(10, 55)
        thick = random.choice([1, 2, 2])
        cv2.polylines(img, [pts], False, (ink, ink, ink), thickness=thick, lineType=cv2.LINE_AA)
        cv2.polylines(mask, [pts], False, 255, thickness=thick, lineType=cv2.LINE_8)

    # Optional blue/purple stamp or text
    if random.random() < 0.6:
        cx, cy = random.randint(30, size - 30), random.randint(30, size - 30)
        r = random.randint(20, 55)
        stamp_col = (random.randint(160, 220), random.randint(40, 90), random.randint(20, 70))
        cv2.circle(img, (cx, cy), r, stamp_col, random.randint(2, 3))
        if random.random() < 0.7:
            cv2.putText(img, "TPA STAMP", (max(5, cx - 40), cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, stamp_col, 2)

    # Optional illumination gradient & mild noise
    if random.random() < 0.5:
        grad = np.linspace(random.uniform(0.82, 0.95), 1.0, size, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if random.random() < 0.6:
        noise = np.random.normal(0, random.uniform(2.0, 6.0), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, mask


class SyntheticECGDataset(Dataset):
    def __init__(self, n_samples: int = 800, size: int = 256) -> None:
        self.n_samples = n_samples
        self.size = size

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, mask = _synth_ecg_patch(self.size)
        x = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        y = torch.from_numpy((mask > 127).astype(np.float32))[None, :, :]
        return x, y


def train_and_export(out_path: Path, epochs: int = 12, samples: int = 800, batch_size: int = 16) -> None:
    device = torch.device("cpu")
    ds = SyntheticECGDataset(n_samples=samples, size=256)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

    model = ECGTraceUNet(in_channels=3, base_ch=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    bce = nn.BCELoss()

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for x, y in dl:
            opt.zero_grad()
            pred = model(x)
            inter = (pred * y).sum(dim=(2, 3))
            union = pred.sum(dim=(2, 3)) + y.sum(dim=(2, 3)) + 1e-5
            dice_loss = 1.0 - (2.0 * inter + 1e-5) / union
            loss = bce(pred, y) + dice_loss.mean()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        print(f"Epoch {ep}/{epochs} - loss: {total_loss / max(1, len(dl)):.4f}")

    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["prob_mask"],
        dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"}, "prob_mask": {0: "batch", 2: "height", 3: "width"}},
        opset_version=17,
    )
    print(f"Exported ONNX model to {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("models/ecg_trace_unet.onnx"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples", type=int, default=800)
    args = parser.parse_args()
    train_and_export(args.out, epochs=args.epochs, samples=args.samples)
