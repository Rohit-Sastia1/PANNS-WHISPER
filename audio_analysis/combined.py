import whisper
import string
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torchaudio
from pytorch.models import Cnn14


# ─────────────────────────── CONFIG ──────────────────────────────────────────

AUDIO_FILE = "Sample4.mp3"

KEYWORDS = ["alexa", "siri", "google"]
PREFIXES_TO_STRIP = ["hey google", "hey siri", "ok google", "hello"]

SAMPLE_RATE     = 16000
N_FFT           = 1024
HOP_LENGTH      = 320
N_MELS          = 64
FMIN, FMAX      = 50, 7600
SEGMENT_SECONDS = 5.0
SEGMENT_SAMPLES = int(SAMPLE_RATE * SEGMENT_SECONDS)

LABELS = ["normal", "whisper"]

CHECKPOINT_PATH = "./outputs/best_model.pth"


# ─────────────────────────── DATA STRUCTURES ─────────────────────────────────

@dataclass
class SegmentResult:
    """Holds the analysis result for one 5-second audio segment."""
    segment_index:  int
    start_sec:      float
    end_sec:        float
    label:          str                      # "normal" | "whisper"
    probs:          List[float]
    transcript:     Optional[str] = None
    keywords_found: List[str]     = field(default_factory=list)
    is_suspicious:  bool          = False


# ─────────────────────────── AUDIO HELPERS ───────────────────────────────────

def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> torch.Tensor:
    """Load any audio file and return a mono float32 waveform at *target_sr*."""
    wav, sr = torchaudio.load(path)

    if wav.shape[0] > 1:                              # stereo → mono
        wav = wav.mean(dim=0, keepdim=True)

    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)

    return wav.squeeze(0)                             # shape: (num_samples,)


def split_into_segments(wav: torch.Tensor,
                        seg_samples: int = SEGMENT_SAMPLES
                        ) -> List[torch.Tensor]:
    """
    Chop *wav* into non-overlapping fixed-length chunks.
    The final chunk is zero-padded if it is shorter than *seg_samples*.
    """
    segments = []
    total = wav.numel()

    for start in range(0, total, seg_samples):
        chunk = wav[start: start + seg_samples]
        if chunk.numel() < seg_samples:              # pad last segment
            chunk = torch.cat([chunk,
                               torch.zeros(seg_samples - chunk.numel())])
        segments.append(chunk)

    return segments


# ─────────────────────────── MODEL LOADING ───────────────────────────────────

def load_audio_model(checkpoint_path: str) -> torch.nn.Module:
    """Load the fine-tuned CNN14 binary classifier (normal vs whisper)."""
    model = Cnn14(
        sample_rate=SAMPLE_RATE,
        window_size=N_FFT,
        hop_size=HOP_LENGTH,
        mel_bins=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        classes_num=527
    )

    in_features = model.fc_audioset.in_features
    model.fc_audioset = torch.nn.Linear(in_features, 2)

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# ─────────────────────────── CLASSIFICATION ──────────────────────────────────

def classify_segment(model: torch.nn.Module,
                     chunk: torch.Tensor) -> tuple[str, List[float]]:
    """Run CNN14 on a single pre-cut waveform chunk."""
    x = chunk.unsqueeze(0)                           # (1, seg_samples)

    with torch.no_grad():
        output = model(x)
        out    = output["clipwise_output"] if isinstance(output, dict) else output
        probs  = torch.softmax(out, dim=1)[0]

    pred_idx = torch.argmax(probs).item()
    return LABELS[pred_idx], probs.tolist()


# ─────────────────────────── TEXT HELPERS ────────────────────────────────────

def clean_sentence(sentence: str, prefixes: List[str]) -> str:
    sentence = sentence.lower().translate(
        str.maketrans('', '', string.punctuation)
    ).strip()

    for prefix in prefixes:
        if sentence.startswith(prefix):
            sentence = sentence[len(prefix):].strip()

    return sentence


def find_keywords(text: str) -> List[str]:
    """Return every keyword that appears in *text* (with duplicates)."""
    translator = str.maketrans('', '', string.punctuation)
    words      = text.lower().translate(translator).split()
    return [w for w in words if w in KEYWORDS]


# ─────────────────────────── PER-SEGMENT TRANSCRIPTION ───────────────────────

def transcribe_segment(whisper_model,
                       chunk: torch.Tensor) -> str:
    """
    Transcribe a single waveform chunk with Whisper.
    Whisper expects a float32 numpy array at 16 kHz.
    """
    audio_np = chunk.numpy().astype("float32")
    result   = whisper_model.transcribe(audio_np,
                                        language="en",
                                        task="transcribe")
    return result["text"].strip()


# ─────────────────────────── FULL PIPELINE ───────────────────────────────────

def analyse_audio(audio_path:      str,
                  audio_model:     torch.nn.Module,
                  whisper_model) -> List[SegmentResult]:
    """
    Main pipeline:
      1. Load full audio
      2. Split into 5-second segments
      3. CNN14 whisper-vs-normal classification per segment
      4. Normal  → Whisper ASR  → keyword detection
         Whisper → record timestamp only (skip ASR)
      5. Return a list of SegmentResult objects (one per segment)
    """
    print(f"\nLoading audio: {audio_path}")
    wav      = load_audio(audio_path)
    segments = split_into_segments(wav)
    duration = wav.numel() / SAMPLE_RATE
    print(f"Duration: {duration:.1f}s  →  {len(segments)} segments of {SEGMENT_SECONDS}s each\n")

    results: List[SegmentResult] = []

    for idx, chunk in enumerate(segments):
        start_sec = idx * SEGMENT_SECONDS
        end_sec   = start_sec + SEGMENT_SECONDS
        ts_str    = f"[{fmt_time(start_sec)} – {fmt_time(end_sec)}]"

        # ── Step 3: classify ─────────────────────────────────────────────────
        label, probs = classify_segment(audio_model, chunk)

        seg = SegmentResult(
            segment_index = idx,
            start_sec     = start_sec,
            end_sec       = end_sec,
            label         = label,
            probs         = probs,
        )

        if label == "whisper":
            # ── Step 4a: whispered → flag, skip ASR ─────────────────────────
            seg.is_suspicious = True
            print(f"  {ts_str}  🔇 WHISPER detected  (p={probs[1]:.2f})")

        else:
            # ── Step 4b: normal → ASR ────────────────────────────────────────
            transcript        = transcribe_segment(whisper_model, chunk)
            seg.transcript    = transcript
            seg.keywords_found = find_keywords(transcript)

            if seg.keywords_found:
                seg.is_suspicious = True
                kw_str = ", ".join(seg.keywords_found)
                print(f"  {ts_str}  🔑 keyword(s) [{kw_str}]  \"{transcript[:60]}…\"")
            else:
                print(f"  {ts_str}  ✔  normal")

        results.append(seg)

    return results


# ─────────────────────────── REPORTING ───────────────────────────────────────

def fmt_time(seconds: float) -> str:
    """Format seconds as MM:SS."""
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def detect_repeated_sentences(results: List[SegmentResult]) -> dict:
    """Find sentences that appear in more than one normal segment."""
    all_sentences = []
    for seg in results:
        if seg.transcript:
            for raw in re.split(r'[.!?\n]+', seg.transcript):
                cleaned = clean_sentence(raw, PREFIXES_TO_STRIP)
                if cleaned:
                    all_sentences.append(cleaned)

    counts = Counter(all_sentences)
    return {s: c for s, c in counts.items() if c > 1}


def print_report(results: List[SegmentResult]) -> None:
    """Print the full analysis report."""

    suspicious = [r for r in results if r.is_suspicious]
    total_dur  = results[-1].end_sec if results else 0

    # ── Keyword summary ──────────────────────────────────────────────────────
    all_kw = []
    for r in results:
        all_kw.extend(r.keywords_found)
    kw_counts = Counter(all_kw)

    print("\n" + "═" * 60)
    print("  KEYWORD COUNTS (entire recording)")
    print("═" * 60)
    for k in KEYWORDS:
        print(f"  {k:<12} {kw_counts[k]}")

    # ── Repeated-sentence detection ──────────────────────────────────────────
    repeated = detect_repeated_sentences(results)

    print("\n" + "═" * 60)
    print("  REPEATED SENTENCES")
    print("═" * 60)
    if repeated:
        for sent, cnt in repeated.items():
            print(f"  ×{cnt}  \"{sent}\"")
    else:
        print("  None detected.")

    # ── Suspicious speech timeline ───────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  SUSPICIOUS SPEECH TIMELINE")
    print("═" * 60)

    if not suspicious:
        print("  No suspicious segments found.")
    else:
        for seg in suspicious:
            ts    = f"{fmt_time(seg.start_sec)} – {fmt_time(seg.end_sec)}"
            kind  = "WHISPER" if seg.label == "whisper" else "KEYWORD"
            extra = ""

            if seg.label == "normal" and seg.keywords_found:
                extra = f"  keywords: {', '.join(seg.keywords_found)}"
                if seg.transcript:
                    preview = seg.transcript[:80].replace('\n', ' ')
                    extra  += f"\n    → \"{preview}\""

            conf = seg.probs[LABELS.index(seg.label)]
            print(f"\n  [{kind}]  {ts}  (conf {conf:.2f}){extra}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print(f"  SUMMARY:  {len(results)} segments  |  "
          f"{len(suspicious)} suspicious  |  "
          f"total duration {fmt_time(total_dur)}")
    print("═" * 60 + "\n")


# ─────────────────────────── ENTRY POINT ─────────────────────────────────────

if __name__ == "__main__":

    print("\nLoading CNN14 classifier …")
    audio_model = load_audio_model(CHECKPOINT_PATH)

    print("Loading Whisper (base) …")
    whisper_model = whisper.load_model("base")

    # Run full pipeline
    results = analyse_audio(AUDIO_FILE, audio_model, whisper_model)

    # Print consolidated report
    print_report(results)