import os
import torch
import torchaudio
from pytorch.models import Cnn14  # adjust if your models.py is in another folder

# ==== CONFIG ====
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 320
N_MELS = 64
FMIN, FMAX = 50, 7600
SEGMENT_SECONDS = 5.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)

LABELS = ["normal", "whisper"]

# ==== AUDIO UTILS ====
def load_audio(path, target_sr=SAMPLE_RATE):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:   # stereo → mono
        wav = torch.mean(wav, dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    wav = wav.squeeze(0)   # (samples,)
    return wav

def segment_or_pad(wav, seg_samples=SEGMENT_SAMPLES):
    if wav.numel() >= seg_samples:
        return wav[:seg_samples]
    else:
        pad_len = seg_samples - wav.numel()
        return torch.cat([wav, torch.zeros(pad_len, dtype=wav.dtype)])

# ==== MODEL LOADER ====
def load_model(pretrained_weight, checkpoint_path):
    # init base model
    model = Cnn14(sample_rate=SAMPLE_RATE,
                  window_size=N_FFT,
                  hop_size=HOP_LENGTH,
                  mel_bins=N_MELS,
                  fmin=FMIN,
                  fmax=FMAX,
                  classes_num=527)
    
    # replace classifier
    in_features = model.fc_audioset.in_features
    model.fc_audioset = torch.nn.Linear(in_features, 2)

    # load fine-tuned weights
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model

# ==== INFERENCE ====
def predict(model, audio_path):
    wav = load_audio(audio_path)
    wav = segment_or_pad(wav)
    wav = wav.unsqueeze(0)   # (1, T)
    
    with torch.no_grad():
        out_dict = model(wav)
        logits = out_dict["clipwise_output"]
        probs = torch.softmax(logits, dim=1)[0]
    
    pred_idx = torch.argmax(probs).item()
    return LABELS[pred_idx], probs.tolist()

# ==== MAIN ====
if __name__ == "__main__":
    checkpoint = "./outputs/best_model.pth"
    pretrained = "D:\\Fine-PANNs\\panns_repo\\weights\\Cnn14_mAP=0.431.pth"

    model = load_model(pretrained, checkpoint)

    test_file = "WhatsApp Audio 2026-01-29 at 3.02.21 PM.wav"   # replace with your own file
    label, probs = predict(model, test_file)

    print(f"Prediction: {label}")
    #print(f"Probabilities: normal={probs[0]:.3f}, whisper={probs[1]:.3f}")
