"""
fine_tune_panns_whisper.py
- Expects: pretrained Cnn14 .pth in weights_dir
- CHAINS data organized in data_dir/normal and data_dir/whisper
- Outputs: checkpoint, best model, and ONNX export
"""

import os
import glob
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

#CONFIG
data_dir = "D:\\Fine-PANNs\\panns_repo\\data\\chains"
weights_dir = "D:\\Fine-PANNs\\panns_repo\\weights"
pretrained_weight = os.path.join(weights_dir, "Cnn14_mAP=0.431.pth")  # edit filename if needed

out_dir = "./outputs"
os.makedirs(out_dir, exist_ok=True)

# audio params
SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 64
FMIN = 50
FMAX = 7600   # fixed to avoid mel filter warning

# training params
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PRINT_EVERY = 50

# label mapping
LABEL_MAP = {"normal": 0, "whisper": 1}

# reproducibility
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)


#DATASET
def load_audio(path, target_sr=SAMPLE_RATE):
    wav, sr = torchaudio.load(path)  # shape (channels, samples)
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    wav = wav.squeeze(0)  # (samples,)
    return wav

def segment_or_pad(wav, seg_samples=SEGMENT_SAMPLES):
    if wav.numel() >= seg_samples:
        start = random.randint(0, wav.numel() - seg_samples)
        return wav[start:start+seg_samples]
    else:
        pad_len = seg_samples - wav.numel()
        return torch.cat([wav, torch.zeros(pad_len, dtype=wav.dtype)])

class WhisperChainsDataset(Dataset):
    def __init__(self, root_dir, split="train", split_ratio=0.8):
        self.files = []
        for lab in ["normal", "whisper"]:
            pattern = os.path.join(root_dir, lab, "*.wav")
            for p in glob.glob(pattern):
                self.files.append((p, LABEL_MAP[lab]))
        random.shuffle(self.files)
        ntrain = int(len(self.files) * split_ratio)
        if split == "train":
            self.files = self.files[:ntrain]
        else:
            self.files = self.files[ntrain:]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path, label = self.files[idx]
        wav = load_audio(path)
        wav = segment_or_pad(wav)
        eps = 1e-6
        rms = torch.sqrt(torch.mean(wav**2) + eps)
        wav = wav / (rms + eps)
        return wav, label


# ========== MODEL LOADING ==========
try:
    from pytorch.models import Cnn14
except Exception as e:
    raise RuntimeError("Could not import Cnn14 from panns repo. Run from repo root.") from e

def build_model(pretrained_path, n_classes=2, freeze_backbone=True):
    model = Cnn14(sample_rate=SAMPLE_RATE,
                  window_size=N_FFT,
                  hop_size=HOP_LENGTH,
                  mel_bins=N_MELS,
                  fmin=FMIN,
                  fmax=FMAX,
                  classes_num=527)

    ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)

    in_features = model.fc_audioset.in_features
    model.fc_audioset = nn.Linear(in_features, n_classes)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if "fc_audioset" not in name:
                param.requires_grad = False
    return model


# ========== COLLATE ==========
def collate_fn(batch):
    waves = [b[0] for b in batch]
    labels = torch.tensor([b[1] for b in batch], dtype=torch.long)
    waves = torch.stack(waves)  # (B, T)
    return waves, labels


# ========== TRAINING LOOP ==========
def train():
    train_ds = WhisperChainsDataset(data_dir, split="train")
    val_ds = WhisperChainsDataset(data_dir, split="val")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True, collate_fn=collate_fn)

    model = build_model(pretrained_weight, n_classes=2, freeze_backbone=True)
    model.to(DEVICE)

    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        for i, (waves, labels) in enumerate(pbar):
            waves = waves.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()

            out_dict = model(waves)
            outputs = out_dict["clipwise_output"]   # <-- FIX

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % PRINT_EVERY == 0:
                pbar.set_postfix({'loss': running_loss / (i + 1)})

        val_acc, val_report, conf = evaluate(model, val_loader)
        print(f"Epoch {epoch+1}: val_acc={val_acc:.4f}")
        print(val_report)

        ckpt_path = os.path.join(out_dir, f"ckpt_epoch{epoch+1}.pth")
        torch.save({"epoch": epoch+1, "model_state": model.state_dict()}, ckpt_path)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_path = os.path.join(out_dir, "best_model.pth")
            torch.save({"epoch": epoch+1, "model_state": model.state_dict()}, best_path)
            print(f"Saved best model to {best_path}")

    print("Training complete. Best val acc:", best_val_acc)
    return os.path.join(out_dir, "best_model.pth")


def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for waves, labels in loader:
            waves = waves.to(DEVICE)
            labels = labels.to(DEVICE)

            out_dict = model(waves)
            outputs = out_dict["clipwise_output"]   # <-- FIX

            preds = torch.argmax(outputs, dim=1)

            ys.extend(labels.cpu().numpy().tolist())
            ps.extend(preds.cpu().numpy().tolist())
    acc = accuracy_score(ys, ps)
    report = classification_report(ys, ps, target_names=["normal","whisper"], zero_division=0)
    conf = confusion_matrix(ys, ps)
    return acc, report, conf


# ========== ONNX EXPORT ==========
def export_to_onnx(model_path, onnx_path="whisper_panns.onnx"):
    model = build_model(pretrained_weight, n_classes=2, freeze_backbone=False)
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"], strict=False)
    model.to("cpu").eval()

    dummy = torch.randn(1, SEGMENT_SAMPLES, dtype=torch.float32)  # ✅ shape (1, T)
    torch.onnx.export(model, dummy, onnx_path,
                      input_names=["waveform"], output_names=["logits"],
                      opset_version=12, dynamic_axes={"waveform": {1: "time"}})
    print("Exported ONNX to", onnx_path)


if __name__ == "__main__":
    best = train()
    export_to_onnx(best, os.path.join(out_dir, "whisper_panns.onnx"))
