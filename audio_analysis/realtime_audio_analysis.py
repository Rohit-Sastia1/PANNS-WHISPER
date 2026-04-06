import whisper, string, re, torch, librosa, sounddevice as sd
import numpy as np, threading, queue, time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import List, Optional
from pytorch.models import Cnn14

# ── CONFIG ────────────────────────────────────────────────────────────────────
KEYWORDS        = ["alexa", "siri", "google"]
PREFIXES        = ["hey google", "hey siri", "ok google", "hello"]
SAMPLE_RATE     = 16000
N_FFT, HOP     = 1024, 320
N_MELS          = 64
FMIN, FMAX      = 50, 7600
SEG_SEC         = 5.0                          # analyse in 5-second windows
SEG_SAMPLES     = int(SAMPLE_RATE * SEG_SEC)
LABELS          = ["normal", "whisper"]
CHECKPOINT_PATH = "./outputs/best_model.pth"

# Sliding-window overlap (0.0 – 1.0).
# 0.5 means each new window shares 50 % of samples with the previous one,
# giving you a new result every 2.5 s instead of every 5 s.
OVERLAP         = 0.5
STEP_SAMPLES    = int(SEG_SAMPLES * (1 - OVERLAP))   # samples between windows

# ── DATA STRUCTURES ───────────────────────────────────────────────────────────
@dataclass
class SegmentResult:
    segment_index:  int
    start_sec:      float
    end_sec:        float
    label:          str
    probs:          List[float]
    transcript:     Optional[str]      = None
    keywords_found: List[str]          = field(default_factory=list)
    is_suspicious:  bool               = False

# ── HELPERS ───────────────────────────────────────────────────────────────────
fmt_time = lambda s: f"{int(s)//60:02d}:{int(s)%60:02d}"

def clean_sentence(s):
    s = s.lower().translate(str.maketrans('', '', string.punctuation)).strip()
    for p in PREFIXES:
        if s.startswith(p):
            s = s[len(p):].strip()
    return s

def find_keywords(text):
    words = text.lower().translate(str.maketrans('', '', string.punctuation)).split()
    return [w for w in words if w in KEYWORDS]

# ── MODEL LOADERS ─────────────────────────────────────────────────────────────
def load_audio_model(path):
    m = Cnn14(
        sample_rate=SAMPLE_RATE, window_size=N_FFT, hop_size=HOP,
        mel_bins=N_MELS, fmin=FMIN, fmax=FMAX, classes_num=527,
    )
    m.fc_audioset = torch.nn.Linear(m.fc_audioset.in_features, 2)
    ckpt = torch.load(path, map_location="cpu")
    m.load_state_dict(ckpt["model_state"])
    return m.eval()

def classify_segment(model, chunk: torch.Tensor):
    with torch.no_grad():
        out   = model(chunk.unsqueeze(0))
        logits = out["clipwise_output"] if isinstance(out, dict) else out
        probs  = torch.softmax(logits, dim=1)[0]
    return LABELS[torch.argmax(probs).item()], probs.tolist()

def transcribe_segment(wmodel, chunk: torch.Tensor):
    return wmodel.transcribe(
        chunk.numpy().astype("float32"), language="en", task="transcribe"
    )["text"].strip()

# ── REAL-TIME ENGINE ──────────────────────────────────────────────────────────
class RealtimeAnalyser:
    """
    Captures microphone audio in a background thread, feeds overlapping
    5-second windows to CNN14 (whisper-detection) and Whisper (ASR), and
    prints results as they arrive.

    Usage
    -----
        analyser = RealtimeAnalyser(audio_model, whisper_model)
        analyser.start()          # begin capturing
        ...
        analyser.stop()           # stop capturing + print final report
    """

    def __init__(self, audio_model, whisper_model, device=None):
        self.audio_model   = audio_model
        self.whisper_model = whisper_model
        self.device        = device          # None → sounddevice default mic

        # Thread-safe ring buffer and analysis queue
        self._ring:  deque      = deque(maxlen=SEG_SAMPLES)  # raw float32 samples
        self._queue: queue.Queue = queue.Queue()              # (chunk_tensor, start_sec)

        self._running        = False
        self._capture_thread = None
        self._analyse_thread = None
        self._lock           = threading.Lock()

        # State
        self._samples_captured = 0   # total samples received
        self._seg_index        = 0
        self._results: List[SegmentResult] = []
        self._all_kw: List[str]            = []
        self._all_sentences: List[str]     = []

    # ── Microphone callback (runs in sounddevice audio thread) ────────────────
    def _mic_callback(self, indata, frames, time_info, status):
        """Called by sounddevice for every small audio block (~10 ms)."""
        if status:
            print(f"  [mic] {status}")
        samples = indata[:, 0].astype(np.float32)     # mono

        with self._lock:
            self._ring.extend(samples)
            self._samples_captured += len(samples)

            # Every STEP_SAMPLES new samples → enqueue a full window
            if self._samples_captured >= SEG_SAMPLES:
                if (self._samples_captured - len(samples)) % STEP_SAMPLES + len(samples) >= STEP_SAMPLES:
                    chunk  = torch.tensor(np.array(self._ring, dtype=np.float32))
                    # Pad if ring isn't full yet (only at start)
                    if chunk.numel() < SEG_SAMPLES:
                        chunk = torch.cat([torch.zeros(SEG_SAMPLES - chunk.numel()), chunk])
                    start_sec = max(0.0, (self._samples_captured - SEG_SAMPLES) / SAMPLE_RATE)
                    self._queue.put((chunk.clone(), start_sec))

    # ── Analysis worker (runs in its own thread) ──────────────────────────────
    def _analyse_worker(self):
        """Dequeues windows and runs CNN14 + Whisper on each."""
        while self._running or not self._queue.empty():
            try:
                chunk, start_sec = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            end_sec = start_sec + SEG_SEC
            label, probs = classify_segment(self.audio_model, chunk)
            seg = SegmentResult(self._seg_index, start_sec, end_sec, label, probs)
            self._seg_index += 1

            if label == "whisper":
                seg.is_suspicious = True
                print(f"  [{fmt_time(start_sec)}–{fmt_time(end_sec)}]  🔇 WHISPER "
                      f"(p={probs[1]:.2f})")
            else:
                seg.transcript      = transcribe_segment(self.whisper_model, chunk)
                seg.keywords_found  = find_keywords(seg.transcript)
                self._all_sentences += [
                    clean_sentence(s) for s in re.split(r'[.!?\n]+', seg.transcript)
                    if clean_sentence(s)
                ]
                if seg.keywords_found:
                    seg.is_suspicious = True
                    self._all_kw.extend(seg.keywords_found)
                    print(f"  [{fmt_time(start_sec)}–{fmt_time(end_sec)}]  🔑 "
                          f"{', '.join(seg.keywords_found)}  "
                          f'"{seg.transcript[:60]}…"')
                else:
                    print(f"  [{fmt_time(start_sec)}–{fmt_time(end_sec)}]  ✔  normal")

            self._results.append(seg)

    # ── Public API ────────────────────────────────────────────────────────────
    def start(self):
        self._running = True
        self._analyse_thread = threading.Thread(
            target=self._analyse_worker, daemon=True
        )
        self._analyse_thread.start()

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self.device,
            blocksize=int(SAMPLE_RATE * 0.01),   # 10 ms blocks
            callback=self._mic_callback,
        )
        self._stream.start()
        print("\n🎙  Listening … Press Ctrl-C to stop.\n")

    def stop(self):
        self._stream.stop()
        self._stream.close()
        self._running = False
        self._analyse_thread.join()
        print_report(self._results, self._all_kw, self._all_sentences)

# ── REPORTING ─────────────────────────────────────────────────────────────────
def print_report(results, all_kw, all_sentences):
    suspicious  = [r for r in results if r.is_suspicious]
    kw_counts   = Counter(all_kw)
    repeated    = {s: c for s, c in Counter(all_sentences).items() if c > 1}

    bar = "═" * 60
    print(f"\n{bar}\n  KEYWORD COUNTS\n{bar}")
    for k in KEYWORDS:
        print(f"  {k:<12} {kw_counts[k]}")

    print(f"\n{bar}\n  REPEATED SENTENCES\n{bar}")
    if repeated:
        [print(f'  ×{c}  "{s}"') for s, c in repeated.items()]
    else:
        print("  None detected.")

    print(f"\n{bar}\n  SUSPICIOUS SPEECH TIMELINE\n{bar}")
    if not suspicious:
        print("  No suspicious segments found.")
    else:
        for seg in suspicious:
            extra = ""
            if seg.label == "normal":
                extra = f"  keywords: {', '.join(seg.keywords_found)}"
                if seg.transcript:
                    extra += f'\n    → "{seg.transcript[:80].replace(chr(10), " ")}"'
            tag = "WHISPER" if seg.label == "whisper" else "KEYWORD"
            conf = seg.probs[LABELS.index(seg.label)]
            print(f"\n  [{tag}]  {fmt_time(seg.start_sec)}–{fmt_time(seg.end_sec)}  "
                  f"(conf {conf:.2f}){extra}")

    total_sec = results[-1].end_sec if results else 0
    print(f"\n{bar}\n  SUMMARY: {len(results)} segments | {len(suspicious)} suspicious | "
          f"{fmt_time(total_sec)}\n{bar}\n")

# ── ENTRY POINT ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nLoading CNN14 …")
    audio_model = load_audio_model(CHECKPOINT_PATH)

    print("Loading Whisper (base) …")
    whisper_model = whisper.load_model("base")

    analyser = RealtimeAnalyser(audio_model, whisper_model)
    analyser.start()

    try:
        while True:
            time.sleep(0.1)          # keep main thread alive
    except KeyboardInterrupt:
        print("\n⏹  Stopping …")
        analyser.stop()
