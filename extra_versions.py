"""
Extra transcript versions and the merged transcript, made after the Whisper one.

For a recording whose Whisper transcript (<stem>.md) exists, this writes into Transcripts/YYYY-MM/_versioni/:
    <stem>.parakeet.txt   NVIDIA Parakeet TDT v3 (local, CPU, free)
    <stem>.gemini.txt     Gemini 3.5 Transcribe via Vertex AI (about $0.35 per hour of audio, from the Cloud credit)
and next to the Whisper transcript:
    <stem> merged.md      the three versions merged piece by piece by Claude Opus through the
                          Claude Code CLI (subscription); Gemini Flash (a few cents) if that fails

The audio is split into ~10-minute pieces at quiet points; Gemini and the merge work piece by piece.
Finished pieces are cached in _versioni/<stem>.*.parts.json, so a failure (no internet, Claude usage
limit) only redoes the missing pieces, and paid Gemini pieces are never paid twice.
Tested on a 10-minute clip (asr-bench): Whisper v2 29% word errors, Parakeet 25%, Gemini 21%, merged 14%.

Manual run:  .venv\\Scripts\\python extra_versions.py "<recording>" [...]
"""

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from datetime import datetime, timedelta
from pathlib import Path

import av
import numpy as np

from merge_prompt import build_prompt

HERE = Path(__file__).resolve().parent
PARAKEET_DIR = HERE / "models" / "parakeet-tdt-0.6b-v3"
CLAUDE_EXE = Path.home() / ".local" / "bin" / "claude.exe"
CLAUDE_MODEL = "claude-opus-5-5"
GEMINI_TRANSCRIBE = "gemini-3.5-transcribe"
GEMINI_MERGE = "gemini-3.8-flash"           # fallback merger
PIECE_SECONDS = 600                          # ~10-minute pieces (the length tested)
EXTRAS_SINCE = datetime(2026, 10, 25)        # the watcher only does recordings from this date on
RETRY_AFTER = 30 * 60                        # after a failure, wait this long before retrying
SR = 16000
LEVEL_DBFS = -20                             # level given to Whisper and Parakeet (see normalize_level)

log = logging.getLogger("transcriber")

GEMINI_PROMPT = """Trascrivi parola per parola questa registrazione di una lezione universitaria.
- Lingua: italiano; i termini tecnici pronunciati in inglese vanno scritti in inglese.
- Trascrivi tutto ciò che dice il docente, senza riassumere, senza saltare frasi, senza correggere lo stile parlato.
- Gli interventi degli studenti: trascrivili se si capiscono, preceduti da "(studente)". Se non si capisce una parola scrivi [inc].
- Non inventare: se non sei sicuro di un termine scrivi la forma più probabile seguita da [?]."""


def fmt_ts(sec: float) -> str:
    return str(timedelta(seconds=int(sec))).rjust(8, "0")


def parse_ts(s: str) -> int:
    h, m, sec = (int(x) for x in s.split(":"))
    return h * 3600 + m * 60 + sec


# ------------------------------------------------------------------ audio --
def load_audio(rec: Path) -> np.ndarray:
    """Decode to 16 kHz mono float32."""
    with av.open(str(rec)) as c:
        r = av.AudioResampler(format="flt", layout="mono", rate=SR)
        parts = [o.to_ndarray().ravel() for fr in c.decode(audio=0) for o in r.resample(fr)]
        parts += [o.to_ndarray().ravel() for o in r.resample(None)]
    return np.concatenate(parts).astype(np.float32)


def normalize_level(x: np.ndarray) -> np.ndarray:
    """Bring the recording to LEVEL_DBFS RMS (peaks clipped) for the local models.
    The phone's unprocessed mic records at about -36 dBFS; at that level the silence filters of
    Parakeet and Whisper threw away much of the speech (2026-11-11 test: Parakeet kept 36% of the words)."""
    rms = float(np.sqrt((x ** 2).mean())) if len(x) else 0.0
    if rms < 1e-6:
        return x
    return np.clip(x * (10 ** (LEVEL_DBFS / 20) / rms), -1, 1).astype(np.float32)


def piece_bounds(x: np.ndarray) -> list[tuple[float, float]]:
    """~PIECE_SECONDS pieces, each cut at the quietest 30 ms within the last minute of the piece."""
    hop, bounds, a = 480, [], 0
    while a < len(x):
        b = a + PIECE_SECONDS * SR
        if b + 120 * SR >= len(x):           # don't leave a tiny last piece
            bounds.append((a / SR, len(x) / SR))
            break
        lo = b - 60 * SR
        frames = x[lo:b][: (b - lo) // hop * hop].reshape(-1, hop)
        cut = lo + int(np.argmin((frames ** 2).mean(1))) * hop
        bounds.append((a / SR, cut / SR))
        a = cut
    return bounds


def write_wav(path: Path, x: np.ndarray):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


# --------------------------------------------------------------- versions --
def run_parakeet(x: np.ndarray, out: Path):
    import onnx_asr
    log.info("  Parakeet (CPU) ...")
    t = time.time()
    model = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", str(PARAKEET_DIR), providers=["CPUExecutionProvider"])
    vad = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])
    segs = [[round(float(s.start), 2), round(float(s.end), 2), s.text.strip()]
            for s in model.with_vad(vad, batch_size=1, max_speech_duration_s=25,
                                    min_silence_duration_ms=500, speech_pad_ms=300).recognize(x, sample_rate=SR)
            if s.text.strip()]
    # start and end of each line, for the merge (segment_lines); written before the .txt, which marks "done"
    out.with_name(out.name[:-4] + ".segments.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
    out.write_text("\n".join(f"[{fmt_ts(a)}] {t}" for a, _, t in segs) + "\n", encoding="utf-8")
    log.info("  Parakeet done in %s", fmt_ts(time.time() - t))


GCLOUD = Path(os.environ["LOCALAPPDATA"]) / "Google" / "Cloud SDK" / "google-cloud-sdk" / "bin" / "gcloud.cmd"
VERTEX_PROJECT = "gen-lang-client-0353600866"


def _gcloud_token(request=None, scopes=None):
    """Access token from the gcloud login (gcloud auth login), valid ~1 hour; refreshed on expiry."""
    tok = subprocess.run([str(GCLOUD), "auth", "print-access-token"], capture_output=True, text=True,
                         check=True, creationflags=subprocess.CREATE_NO_WINDOW).stdout.strip()
    return tok, datetime.utcnow() + timedelta(minutes=50)


def gemini_client():
    """Gemini through Vertex AI: paid from the Google Cloud credit. The AI Studio key (GEMINI_API_KEY)
    is not used: on this account it bills the card instead of the credit."""
    from google import genai
    from google.oauth2.credentials import Credentials
    tok, exp = _gcloud_token()
    creds = Credentials(tok, expiry=exp, refresh_handler=_gcloud_token)
    return genai.Client(vertexai=True, project=VERTEX_PROJECT, location="global", credentials=creds)


def with_retries(fn, what, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # 503 "high demand" is common and temporary
            if i == tries - 1:
                raise
            log.warning("  %s failed (%s), retrying", what, str(e)[:120])
            time.sleep(30 * (i + 1))


def flac_bytes(x: np.ndarray) -> bytes:
    """16 kHz mono FLAC in memory (Vertex takes audio inline; a 10-minute piece is ~11 MB)."""
    import io
    buf = io.BytesIO()
    with av.open(buf, "w", format="flac") as c:
        s = c.add_stream("flac", rate=SR, layout="mono")
        fr = av.AudioFrame.from_ndarray((np.clip(x, -1, 1) * 32767).astype("<i2")[None, :], format="s16", layout="mono")
        fr.sample_rate = SR
        for p in s.encode(fr):
            c.mux(p)
        for p in s.encode(None):
            c.mux(p)
    return buf.getvalue()


def gemini_transcribe_piece(client, x: np.ndarray, tmp: Path) -> tuple[str, int, int]:
    from google.genai import types
    audio = types.Part.from_bytes(data=flac_bytes(x), mime_type="audio/flac")
    r = client.models.generate_content(model=GEMINI_TRANSCRIBE, contents=[audio, GEMINI_PROMPT],
                                       config=types.GenerateContentConfig(temperature=0))
    text = r.text or ""
    if not text and r.candidates:  # the transcribe model answers in audio_transcription parts
        text = " ".join(p.audio_transcription.text or "" for p in (r.candidates[0].content.parts or [])
                        if getattr(p, "audio_transcription", None))
    u = r.usage_metadata
    return text.strip(), u.prompt_token_count or 0, u.candidates_token_count or 0


def load_parts(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_parts(path: Path, parts: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(parts, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def run_gemini(x: np.ndarray, bounds, out: Path, parts_file: Path):
    parts = load_parts(parts_file)
    client = gemini_client()
    with tempfile.TemporaryDirectory() as td:
        for i, (a, b) in enumerate(bounds):
            if str(i) in parts:
                continue
            log.info("  Gemini Transcribe piece %d/%d (%s-%s) ...", i + 1, len(bounds), fmt_ts(a), fmt_ts(b))
            text, tin, tout = with_retries(
                lambda: gemini_transcribe_piece(client, x[int(a * SR):int(b * SR)], Path(td) / "piece.wav"), "Gemini")
            parts[str(i)] = {"start": a, "text": text, "tokens_in": tin, "tokens_out": tout}
            save_parts(parts_file, parts)
    out.write_text("\n".join(f"[{fmt_ts(parts[str(i)]['start'])}] {parts[str(i)]['text']}"
                             for i in range(len(bounds))) + "\n", encoding="utf-8")
    tin = sum(p["tokens_in"] for p in parts.values())
    tout = sum(p["tokens_out"] for p in parts.values())
    log.info("  Gemini done: %d pieces, %d/%d tokens (~$%.2f)", len(bounds), tin, tout, tin * 2e-6 + tout * 12e-6)


# ------------------------------------------------------------------ merge --
_STAMP = re.compile(r"^\**\[(\d{2}:\d{2}:\d{2})\]\**\s*(.*)$")


def timed_lines(text: str) -> list[tuple[float, int, str]]:
    """(time that decides the piece, time shown, text) for every '[hh:mm:ss] text' line."""
    return [(parse_ts(m[1]), parse_ts(m[1]), m[2]) for line in text.splitlines()
            if (m := _STAMP.match(line.strip())) and m[2]]


def whisper_segments_path(whisper_md: Path) -> Path:
    return whisper_md.parent / "_versioni" / (whisper_md.stem + ".whisper.segments.json")


def segment_lines(segments: Path, fallback: Path) -> list[tuple[float, int, str]]:
    """A version by segment ([start, end, text] in a .segments.json), each put in the piece that holds
    its middle. Placed by its start, text that crossed a piece boundary was merged twice: the end of a
    Whisper paragraph (up to 90 s in the .md) or of a Parakeet line (up to 25 s).
    Older transcripts have no segments file: use the stamped lines of `fallback`."""
    if not segments.exists():
        return timed_lines(fallback.read_text(encoding="utf-8"))
    return [((a + b) / 2, int(a), t) for a, b, t in json.loads(segments.read_text(encoding="utf-8"))]


def window(lines, a, b) -> str:
    return "\n".join(f"[{fmt_ts(shown)}] {s}" for t, shown, s in lines if a <= t < b)


def merge_with_claude(prompt: str) -> str:
    if not CLAUDE_EXE.exists():
        raise RuntimeError("Claude Code CLI not installed")
    with tempfile.TemporaryDirectory() as empty:  # no tools, no project files, nothing saved
        r = subprocess.run([str(CLAUDE_EXE), "-p", "--model", CLAUDE_MODEL, "--tools", "",
                            "--no-session-persistence", "--setting-sources", "", "--output-format", "json"],
                           input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=empty,
                           timeout=20 * 60, creationflags=subprocess.CREATE_NO_WINDOW)
    res = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    if r.returncode != 0 or res.get("is_error") or not res.get("result"):
        raise RuntimeError(f"claude -p failed: {(res.get('result') or r.stderr or r.stdout).strip()[:200]}")
    return res["result"].strip()


def merge_with_gemini(prompt: str) -> str:
    from google.genai import types
    client = gemini_client()
    r = with_retries(lambda: client.models.generate_content(
        model=GEMINI_MERGE, contents=prompt, config=types.GenerateContentConfig(temperature=0)), "Gemini merge")
    if not r.text:
        raise RuntimeError("Gemini merge returned no text")
    return r.text.strip()


def merge_context(whisper_md: Path) -> str:
    """Glossari/<materia>_contesto.md of the recording's course, if any (materia from the Whisper header)."""
    m = re.search(r"\*\*Materia:\*\*\s*(\S+)", whisper_md.read_text(encoding="utf-8")[:2000])
    if not m or m[1] in ("—", "-"):
        return ""
    f = whisper_md.parents[2] / "Glossari" / f"{m[1]}_contesto.md"  # <root>/Transcripts/YYYY-MM/<stem>.md
    return f.read_text(encoding="utf-8") if f.exists() else ""


def run_merge(bounds, lines: dict[str, list], parts_file: Path, context: str = "") -> dict:
    """lines: version name -> [(time that decides the piece, time shown, text)]."""
    parts = load_parts(parts_file)
    for i, (a, b) in enumerate(bounds):
        if str(i) in parts:
            continue
        # stamps are whole seconds and each piece starts where the previous one ends
        versions = [(name, window(ls, int(a), int(b))) for name, ls in lines.items()]
        versions = [(n, t) for n, t in versions if t.strip()]
        if not versions:
            parts[str(i)] = {"text": "", "by": "-"}
            continue
        prompt = build_prompt(versions, context)
        log.info("  Merge piece %d/%d ...", i + 1, len(bounds))
        try:
            text, by = merge_with_claude(prompt), "Claude Opus"
        except Exception as e:
            log.warning("  Claude merge failed (%s); using Gemini", str(e)[:150])
            text, by = merge_with_gemini(prompt), "Gemini Flash"
        parts[str(i)] = {"text": text, "by": by}
        save_parts(parts_file, parts)
    return parts


# ------------------------------------------------------------- recording --
def versions_dir(whisper_md: Path) -> Path:
    return whisper_md.parent / "_versioni"


def merged_path(whisper_md: Path) -> Path:
    return whisper_md.with_name(whisper_md.stem + " merged.md")


def make_extras(rec: Path, whisper_md: Path):
    """Parakeet + Gemini versions and the merged transcript for one recording (resumable)."""
    vd = versions_dir(whisper_md)
    vd.mkdir(exist_ok=True)
    stem = whisper_md.stem
    log.info("Extra versions for %s ...", rec.name)
    t0 = time.time()
    x = load_audio(rec)
    bounds = piece_bounds(x)

    parakeet = vd / f"{stem}.parakeet.txt"
    if not parakeet.exists():
        run_parakeet(normalize_level(x), parakeet)
    gemini = vd / f"{stem}.gemini.txt"
    if not gemini.exists():
        # Gemini copes with the raw level, but skipped a little less at the raised one (10.7% -> 9.8% word errors)
        run_gemini(normalize_level(x), bounds, gemini, vd / f"{stem}.gemini.parts.json")

    sources = {"gemini-transcribe": timed_lines(gemini.read_text(encoding="utf-8")),
               "parakeet": segment_lines(vd / f"{stem}.parakeet.segments.json", parakeet),
               "whisper-large-v2": segment_lines(whisper_segments_path(whisper_md), whisper_md)}
    context = merge_context(whisper_md)
    if context:
        log.info("  Merge context: %d words from Glossari", len(context.split()))
    parts = run_merge(bounds, sources, vd / f"{stem}.merge.parts.json", context)

    by = sorted({p["by"] for p in parts.values() if p["by"] != "-"})
    body = "\n\n".join(parts[str(i)]["text"] for i in range(len(bounds)) if parts[str(i)]["text"])
    body = re.sub(r"^\[(\d{2}:\d{2}:\d{2})\]", r"**[\1]**", body, flags=re.M)
    header = [
        f"# {stem} (merged)",
        "",
        f"- **Audio:** `Recordings/{rec.parent.name}/{rec.name}` ({fmt_ts(len(x) / SR)})",
        "- **Sources:** Gemini 3.5 Transcribe, Parakeet TDT v3, Whisper large-v2 (in `_versioni/`)",
        f"- **Merged by:** {', '.join(by) or '-'}, {datetime.now():%Y-%m-%d %H:%M}, {len(bounds)} pieces",
        f"- **[?]** = the versions disagree and no reading is clearly right: {body.count('[?]')} spots",
        "",
        "---",
        "",
    ]
    out = merged_path(whisper_md)
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text("\n".join(header) + body + "\n", encoding="utf-8")
    tmp.replace(out)
    log.info("Done   %s  (in %s)", out.name, fmt_ts(time.time() - t0))


_next_try: dict[Path, float] = {}


def process_next(recordings_with_md) -> bool:
    """Called by the watcher when Whisper has nothing to do: make extras for ONE recording.
    recordings_with_md: iterable of (recording, whisper_md). Returns True if it did work."""
    now = time.time()
    for rec, md in recordings_with_md:
        if merged_path(md).exists() or not md.exists() or _next_try.get(rec, 0) > now:
            continue
        m = re.match(r"(\d{4}-\d{2}-\d{2})", rec.stem)  # recordings are named "YYYY-MM-DD HHMM..."
        if not m or datetime.strptime(m[1], "%Y-%m-%d") < EXTRAS_SINCE:
            continue
        try:
            make_extras(rec, md)
        except Exception:
            log.exception("Extra versions failed for %s (retry in %d min)", rec.name, RETRY_AFTER // 60)
            _next_try[rec] = time.time() + RETRY_AFTER
        return True
    return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S", handlers=[logging.StreamHandler(sys.stdout),
                                                      logging.FileHandler(HERE / "extra_versions.log", encoding="utf-8")])
    for noisy in ("httpx", "httpx2", "google_genai", "google"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for arg in sys.argv[1:]:
        rec = Path(arg)
        md = next((r / "Transcripts" / rec.parent.name / (rec.stem + ".md")
                   for r in rec.parents if (r / "Transcripts").is_dir()), None)
        if md is None or not md.exists():
            print("No Whisper transcript for", rec)
            continue
        make_extras(rec, md)
