"""
Class recording auto-transcriber.

Watches the Easy Voice Recorder folder (synced from the phone via Google Drive),
moves each new recording into the notes folder, and transcribes it with
Whisper large-v3 on the GPU (faster-whisper / CTranslate2, float16).

Layout produced:
    Audio to text notes/
        Recordings/2026-09/2026-09-29 0510.m4a
        Transcripts/2026-09/2026-09-29 0510.md   (timestamped, readable)
        Transcripts/2026-09/2026-09-29 0510.txt  (plain text, for pasting into an LLM)
        Transcripts/2026-09/2026-09-29 0510 merged.md  (Whisper + Parakeet + Gemini merged, see extra_versions.py)

Run:  .venv\\Scripts\\python transcriber.py          (loop forever)
      .venv\\Scripts\\python transcriber.py --once   (process what's there, then exit)
"""

import argparse
import atexit
import gc
import json
import logging
import msvcrt
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------- config ---
INBOX = Path(r"G:\My Drive\Easy Voice Recorder")
# One watcher serves several courses. Each course folder has Recordings/, Transcripts/, Glossari/.
# A recording goes to the course whose Glossari/ holds its subject (see pick_subject).
ISMA = Path(r"G:\My Drive\Documenti\Aeronautica Militare\ISMA")
M2_ROOT = ISMA / "M2" / "Audio to text notes"   # also holds the shared Glossari/materia_attiva.txt
ROOTS = [M2_ROOT, ISMA / "M1" / "Audio to text notes", ISMA / "M7" / "Audio to text notes",
         ISMA / "M5" / "Audio to text notes",
         ISMA / "Voice recording tests"]         # subject "test": name the recording "test ..." on the phone
DEFAULT_ROOT = M2_ROOT

MODEL = "large-v2"          # most complete on long lectures (v3 / v3-turbo dropped passages)
DEVICE = "cuda"
COMPUTE_TYPE = "float16"    # ~4.5 GB VRAM on the 3070
LANGUAGE = "it"             # set to None for auto-detect (e.g. mixed English lectures)

# Per-subject prompt. Glossari/<materia>.txt holds ONE short sentence (< 20 words) used as
# initial_prompt. Keep it short: long term lists made Whisper skip whole passages.
# Spelling of acronyms is fixed afterwards by Glossari/correzioni/<materia>.txt.
# Subject = a glossary name found in the recording's filename (rename it on the phone,
# e.g. "ordinamento 20260929 ..." or "potere aereo 20261002 ..."; spaces/_/- are ignored), otherwise the name in Glossari/materia_attiva.txt.
ACTIVE_SUBJECT_FILE = M2_ROOT / "Glossari" / "materia_attiva.txt"
GENERIC_PROMPT = "Lezione universitaria in italiano."

POLL_SECONDS = 30           # how often to check the inbox
STABLE_SECONDS = 60         # file size must stay unchanged this long (Drive still syncing)
AUDIO_EXTS = {".m4a", ".mp3", ".wav", ".aac", ".ogg", ".opus", ".flac", ".3gp", ".amr", ".webm"}
PARAGRAPH_GAP = 2.0         # seconds of silence that start a new paragraph
PARAGRAPH_MAX = 90.0        # force a new paragraph after this many seconds
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
LOG_FILE = HERE / "transcriber.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    # pythonw has no console (sys.stdout is None), so only log to the console when there is one
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8")]
    + ([logging.StreamHandler(sys.stdout)] if sys.stdout else []),
)
log = logging.getLogger("transcriber")
for noisy in ("httpx", "httpx2", "huggingface_hub", "faster_whisper", "google_genai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Under pythonw an uncaught error would kill the process silently: log it instead.
sys.excepthook = lambda t, v, tb: log.critical("Watcher crashed", exc_info=(t, v, tb))

# Only one watcher at a time (two would steal each other's files). The lock is held
# for the life of the process and released by Windows when it exits, however it exits.
_lock_file = open(HERE / "transcriber.lock", "w")
try:
    msvcrt.locking(_lock_file.fileno(), msvcrt.LK_NBLCK, 1)
except OSError:
    if sys.stdout:
        print("Another transcriber is already running; stop it first (stop.bat).")
    sys.exit(0)
atexit.register(lambda: log.info("Watcher process exiting (pid %d)", os.getpid()))


def add_cuda_dlls():
    """Make the pip-installed cuBLAS/cuDNN DLLs visible to CTranslate2 on Windows."""
    import site
    for sp in site.getsitepackages():
        for sub in ("nvidia/cublas/bin", "nvidia/cudnn/bin", "nvidia/cuda_nvrtc/bin"):
            d = Path(sp) / sub
            if d.is_dir():
                os.add_dll_directory(str(d))
                os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]


add_cuda_dlls()
from faster_whisper import WhisperModel  # noqa: E402

import extra_versions  # noqa: E402  (Parakeet + Gemini versions and the merged transcript)

# silence filter: short gaps split speech into small chunks, padding avoids clipping words
VAD = {"min_silence_duration_ms": 500, "speech_pad_ms": 400}

_model = None


def get_model():
    global _model
    if _model is None:
        log.info("Loading Whisper %s on %s (%s)...", MODEL, DEVICE, COMPUTE_TYPE)
        t = time.time()
        _model = WhisperModel(MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
        log.info("Model loaded in %.0fs", time.time() - t)
    return _model


def release_model():
    """Free VRAM while idle so the GPU is available for other things."""
    global _model
    if _model is not None:
        _model = None
        gc.collect()
        log.info("Model unloaded (idle)")


# ------------------------------------------------------------- helpers -----
def recording_datetime(path: Path) -> datetime:
    """Easy Voice Recorder names files 'YYYYMMDD HHMMSS.m4a'; fall back to mtime."""
    m = re.search(r"(\d{8})[ _-]?(\d{6})", path.stem)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    m = re.search(r"(?<!\d)(\d{6})[ _-](\d{6})(?!\d)", path.stem)  # Samsung "Voce 261001_090603" = YYMMDD_HHMMSS
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
        except ValueError:
            pass
    m = re.match(r"(\d{4}-\d{2}-\d{2}) (\d{4})", path.stem)  # our renamed form
    if m:
        return datetime.strptime(m.group(1) + m.group(2), "%Y-%m-%d%H%M")
    return datetime.fromtimestamp(path.stat().st_mtime)


def clean_name(dt: datetime, original: Path) -> str:
    base = dt.strftime("%Y-%m-%d %H%M")
    # keep any custom title the user typed on the phone, e.g. "Meteorologia 20260929 051022"
    extra = re.sub(r"(?<!\d)(?:\d{8}[ _-]?\d{6}|\d{6}[ _-]\d{6})(?!\d)", "", original.stem)
    extra = re.sub(r"^Voce\b", "", extra).strip(" _-")
    return f"{base} {extra}" if extra else base


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    i = 2
    while True:
        p = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not p.exists():
            return p
        i += 1


def fmt_ts(sec: float) -> str:
    return str(timedelta(seconds=int(sec))).rjust(8, "0")


_seen_sizes: dict[Path, tuple[int, float]] = {}


def is_ready(path: Path) -> bool:
    """True once the file size hasn't changed for STABLE_SECONDS and it can be opened."""
    try:
        size = path.stat().st_size
    except OSError:
        return False
    now = time.time()
    prev = _seen_sizes.get(path)
    if prev is None or prev[0] != size:
        _seen_sizes[path] = (size, now)
        return False
    if size == 0 or now - prev[1] < STABLE_SECONDS:
        return False
    try:
        with open(path, "rb"):
            pass
    except OSError:
        return False
    return True


# ---------------------------------------------------------- pipeline -------
def claim_inbox_files():
    """Move finished recordings from the phone inbox into Recordings/YYYY-MM/."""
    if not INBOX.is_dir():
        log.warning("Inbox not found: %s (is Google Drive running?)", INBOX)
        return
    for gone in [p for p in _seen_sizes if not p.exists()]:
        _seen_sizes.pop(gone)
    for f in sorted(INBOX.iterdir()):
        if not f.is_file() or f.suffix.lower() not in AUDIO_EXTS:
            continue
        if not is_ready(f):
            continue
        dt = recording_datetime(f)
        _, _, root = pick_subject(f)
        dest_dir = root / "Recordings" / dt.strftime("%Y-%m")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = unique(dest_dir / (clean_name(dt, f) + f.suffix.lower()))
        shutil.move(str(f), str(dest))
        _seen_sizes.pop(f, None)
        log.info("Moved  %s  ->  %s", f.name, dest.relative_to(root.parent))


def root_of(rec: Path) -> Path:
    return next((r for r in ROOTS if r in rec.parents), DEFAULT_ROOT)


def transcript_path(rec: Path) -> Path:
    return root_of(rec) / "Transcripts" / rec.parent.name / (rec.stem + ".md")


def pending_recordings():
    return sorted(
        p for r in ROOTS if (r / "Recordings").is_dir() for p in (r / "Recordings").rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not transcript_path(p).exists()
    )


def _norm(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", s.lower())


def pick_subject(rec: Path):
    """Return (subject, initial prompt, course root) for a recording."""
    subjects = {}  # normalized name -> (subject name, file, course root)
    for r in ROOTS:
        for p in (r / "Glossari").glob("*.txt"):
            if p != ACTIVE_SUBJECT_FILE:
                subjects[_norm(p.stem)] = (p.stem.lower(), p, r)
    name = _norm(rec.stem)
    key = next((k for k in subjects if k in name), None)
    if key is None and ACTIVE_SUBJECT_FILE.exists():
        active = ACTIVE_SUBJECT_FILE.read_text(encoding="utf-8").strip()
        key = _norm(active) if _norm(active) in subjects else None
        if active and key is None:
            log.warning("materia_attiva.txt says '%s' but no Glossari/%s.txt exists", active, active)
    if key is None:
        return None, GENERIC_PROMPT, root_of(rec)
    subject, f, root = subjects[key]
    words = " ".join(f.read_text(encoding="utf-8").split())
    return subject, words or GENERIC_PROMPT, root


# ------------------------------------------------------ cleanup ------------
# Phrases Whisper invents during silence (learned from YouTube subtitles).
HALLUCINATIONS = [
    r"Grazie a tutti per (?:essere stati con noi|la visione|l'attenzione)[.!]?",
    r"Grazie per (?:la visione|l'ascolto|aver guardato)[.!]?",
    r"Sottotitoli (?:creati dalla comunità Amara\.org|(?:e revisione )?a cura di [^.]*)[.!]?",
    r"Iscriviti al canale[^.]*[.!]?",
    r"(?:Continua|Seguite?ci)[^.]{0,30}prossimo video[.!]?",
]
_LONE_THANKS = re.compile(r"(?:Grazie(?: mille| a tutti)?|Ciao)[.!]?", re.IGNORECASE)
_HALLU_RE = re.compile(r"\s*(?:" + "|".join(HALLUCINATIONS) + r")", re.IGNORECASE)
# 3+ back-to-back repeats of a phrase of >= 8 chars, or 4+ of anything -> keep one
_REPEAT_LONG = re.compile(r"(\b[^.?!,]{8,80}?)(?:[.,!?]?\s+\1\b){2,}", re.IGNORECASE)
_REPEAT_ANY = re.compile(r"(\b\w+(?:\s+\w+){0,2}?)(?:[.,!?]?\s+\1\b){3,}", re.IGNORECASE)


def load_corrections(subject, root):
    """Glossari/correzioni/<materia>.txt: lines 'regex => replacement' (case-sensitive)."""
    rules = []
    f = root / "Glossari" / "correzioni" / f"{subject}.txt"
    if subject and f.exists():
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#") or "=>" not in line:
                continue
            pat, rep = (x.strip() for x in line.split("=>", 1))
            try:
                rules.append((re.compile(pat), rep))
            except re.error as e:
                log.warning("Bad regex in %s line %d: %s", f.name, n, e)
    return rules


def clean_text(text, corrections):
    text = _HALLU_RE.sub("", text)
    text = _REPEAT_LONG.sub(r"\1", text)
    text = _REPEAT_ANY.sub(r"\1", text)
    for pat, rep in corrections:
        text = pat.sub(rep, text)
    return re.sub(r"\s{2,}", " ", text).strip()


def transcribe(rec: Path):
    model = get_model()
    subject, prompt, root = pick_subject(rec)
    log.info("Transcribing %s  [materia: %s] ...", rec.relative_to(root.parent), subject or "generica")
    t0 = time.time()
    # decoded here (16 kHz mono) so the level can be raised: quiet recordings lost speech to the silence filter
    audio = extra_versions.normalize_level(extra_versions.load_audio(rec))
    segments, info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=5,
        vad_filter=True,                       # skip silence, reduces hallucinations
        vad_parameters=VAD,
        condition_on_previous_text=False,      # avoids invented text / repetition loops
        initial_prompt=prompt,
        # NB: hallucination_silence_threshold was tried and skipped whole stretches of
        # real speech; hallucinations are removed by clean_text() instead.
    )

    corrections = load_corrections(subject, root)
    paragraphs = []  # (start, text)
    cur_start, cur_text, last_end, prev = None, [], 0.0, None
    seg_list = []  # [start, end, text] per segment, for the merge (extra_versions.whisper_lines)
    for s in segments:
        text = s.text.strip()
        # drop empty segments, lone "Grazie." (classic silence hallucination),
        # and verbatim repeats of the previous segment
        if not text or _LONE_THANKS.fullmatch(text) or text == prev:
            continue
        prev = text
        text = clean_text(text, corrections)
        if not text:
            continue
        seg_list.append([round(s.start, 2), round(s.end, 2), text])
        new_para = cur_start is None or (s.start - last_end) > PARAGRAPH_GAP or (s.start - cur_start) > PARAGRAPH_MAX
        if new_para and cur_text:
            paragraphs.append((cur_start, " ".join(cur_text)))
            cur_text = []
        if new_para:
            cur_start = s.start
        cur_text.append(text)
        last_end = s.end
    if cur_text:
        paragraphs.append((cur_start, " ".join(cur_text)))
    # repeats can also span segment boundaries
    paragraphs = [(st, clean_text(tx, [])) for st, tx in paragraphs]

    elapsed = time.time() - t0
    dt = recording_datetime(rec)
    out_md = transcript_path(rec)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    header = [
        f"# {rec.stem}",
        "",
        f"- **Recorded:** {dt.strftime('%A %d %B %Y, %H:%M')}",
        f"- **Materia:** {subject or '—'}",
        f"- **Duration:** {fmt_ts(info.duration)}",
        f"- **Language:** {info.language} ({info.language_probability:.0%})",
        f"- **Audio:** `Recordings/{rec.parent.name}/{rec.name}`",
        f"- **Model:** whisper {MODEL}, transcribed {datetime.now():%Y-%m-%d %H:%M} in {fmt_ts(elapsed)}",
        "",
        "---",
        "",
    ]
    body = [f"**[{fmt_ts(start)}]** {text}\n" for start, text in paragraphs]

    # write .txt and the segments first; the .md is the "done" marker, so write it last (atomically)
    seg_file = extra_versions.whisper_segments_path(out_md)
    seg_file.parent.mkdir(exist_ok=True)
    seg_file.write_text(json.dumps(seg_list, ensure_ascii=False), encoding="utf-8")
    out_md.with_suffix(".txt").write_text("\n\n".join(t for _, t in paragraphs) + "\n", encoding="utf-8")
    tmp = out_md.with_suffix(".md.tmp")
    tmp.write_text("\n".join(header + body), encoding="utf-8")
    tmp.replace(out_md)

    speed = info.duration / elapsed if elapsed else 0
    log.info("Done   %s  (%s audio in %s, %.1fx realtime)", out_md.relative_to(root.parent),
             fmt_ts(info.duration), fmt_ts(elapsed), speed)


def all_recordings():
    return sorted(
        p for r in ROOTS if (r / "Recordings").is_dir() for p in (r / "Recordings").rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )


def process_once():
    claim_inbox_files()
    todo = pending_recordings()
    for rec in todo:
        try:
            transcribe(rec)
        except Exception:
            log.exception("Failed to transcribe %s (will retry next cycle)", rec.name)
    if todo:
        return True
    # Whisper is idle: add the Parakeet/Gemini versions and the merged transcript, one recording per cycle
    release_model()
    return extra_versions.process_next((rec, transcript_path(rec)) for rec in all_recordings())


def make_dirs():
    for r in ROOTS:
        for d in ("Recordings", "Transcripts", "Glossari"):
            (r / d).mkdir(parents=True, exist_ok=True)


def watch(wake=None, on_cycle=None):
    """Loop forever. `wake` (a threading.Event) cuts the wait short; `on_cycle(started, did_work)`
    is told when each cycle starts and ends (used by tray.py for the icon)."""
    log.info("Watching %s", INBOX)
    while True:
        try:
            if on_cycle:
                on_cycle(True, None)
            did_work = process_once()
            if not did_work and not _seen_sizes:
                release_model()
            if on_cycle:
                on_cycle(False, did_work)
        except Exception:
            log.exception("Unexpected error in main loop")
        if wake:
            wake.wait(POLL_SECONDS)
            wake.clear()
        else:
            time.sleep(POLL_SECONDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="process current files and exit")
    args = ap.parse_args()

    make_dirs()

    if args.once:
        # skip the stability wait for a manual one-shot run
        global STABLE_SECONDS
        STABLE_SECONDS = 0
        claim_inbox_files()  # first pass only records sizes
        time.sleep(1)
        process_once()
        return

    watch()


if __name__ == "__main__":
    main()
