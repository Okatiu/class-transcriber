"""
Class transcriber with a notification-area (tray) icon instead of a console window.

The watcher loop from transcriber.py runs in a background thread; the icon shows its state:
    green  = idle, watching the inbox
    orange = working (moving, transcribing, extra versions, merge)
    red    = the last cycle logged an error (see the log); turns green again after a clean cycle
Hover for the last log line. Menu: open transcripts / inbox / log, check now, quit.
A notification pops up when a merged transcript is ready, and when Claude can't merge (e.g. login
expired) so Gemini Flash does it instead.

Run:  .venv\\Scripts\\pythonw tray.py     (start_hidden.vbs does this at login)
Exit code 0 = quit from the menu (or another watcher already running): start_hidden.vbs stops.
Any other exit = crash: start_hidden.vbs starts it again after 60 s.
"""

import logging
import os
import sys
import threading
from pathlib import Path

import pystray
from PIL import Image, ImageDraw

import transcriber as T  # takes the single-instance lock; exits with 0 if another watcher runs

COLORS = {"idle": (46, 160, 67), "busy": (230, 140, 20), "error": (210, 50, 50)}
LABELS = {"idle": "idle, watching", "busy": "working", "error": "error, see the log"}

state = "idle"
last_line = "starting"
cycle_errors = False
warned = set()  # warnings already shown for the recording being processed
wake = threading.Event()
icon = None


def make_image(color):
    """A white microphone on a coloured disc, 64x64."""
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse((1, 1, 63, 63), fill=color + (255,))
    w = (255, 255, 255, 255)
    d.rounded_rectangle((24, 10, 40, 38), radius=8, fill=w)       # capsule
    d.arc((17, 20, 47, 46), start=0, end=180, fill=w, width=4)   # holder
    d.line((32, 46, 32, 53), fill=w, width=4)                     # stem
    d.line((23, 54, 41, 54), fill=w, width=4)                     # base
    return img


IMAGES = {k: make_image(c) for k, c in COLORS.items()}


def refresh():
    if icon is None:
        return
    icon.icon = IMAGES[state]
    tip = f"Class transcriber: {LABELS[state]}\n{last_line}"
    icon.title = tip[:127]  # Windows tooltip limit
    icon.update_menu()


def set_state(new):
    global state
    if new != state:
        state = new
        refresh()


class TrayHandler(logging.Handler):
    """Mirrors the log into the icon: last line in the tooltip, errors turn it red."""

    def emit(self, record):
        global last_line, cycle_errors
        try:
            msg = record.getMessage().strip()
            stamp = T.datetime.fromtimestamp(record.created).strftime("%d/%m %H:%M")
            last_line = f"{stamp}  {msg}"
            if record.levelno >= logging.ERROR:
                cycle_errors = True
                set_state("error")
                if icon is not None:
                    icon.notify(msg[:200], "Class transcriber: error")
            elif msg.startswith(("Moved", "Transcribing", "Extra versions", "Loading Whisper")):
                set_state("busy")
                if msg.startswith("Extra versions"):
                    warned.clear()
            if msg.startswith("Claude merge failed") and "claude" not in warned and icon is not None:
                warned.add("claude")  # once per recording: every piece logs it
                why = "sign in again: run claude, then /login" if "authenticate" in msg else msg[:150]
                icon.notify(f"Merging with Gemini instead. {why}", "Claude merge failed")
            if msg.startswith("Done") and msg.endswith(")") and " merged.md" in msg and icon is not None:
                name = msg[len("Done"):].split("  (")[0].strip()
                icon.notify(name, "Merged transcript ready")
            refresh()
        except Exception:
            pass  # never let the icon break the logging


def on_cycle(started, did_work):
    global cycle_errors
    if started:
        cycle_errors = False
        return
    if not cycle_errors:
        set_state("idle")


def worker():
    T.make_dirs()
    T.watch(wake=wake, on_cycle=on_cycle)


def crash(args):
    T.log.critical("Watcher thread crashed", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    os._exit(1)  # start_hidden.vbs restarts it


def active_transcripts():
    try:
        root = T.pick_subject(Path("x"))[2]  # course of materia_attiva.txt
    except Exception:
        root = T.DEFAULT_ROOT
    return root / "Transcripts"


def open_path(p):
    def _open(_icon=None, _item=None):
        try:
            os.startfile(str(p() if callable(p) else p))
        except OSError as e:
            T.log.warning("Could not open %s: %s", p, e)
    return _open


def check_now(_icon, _item):
    T.log.info("Check requested from the tray")
    wake.set()


def quit_app(_icon, _item):
    T.log.info("Quit from the tray")
    _icon.visible = False
    _icon.stop()
    os._exit(0)  # a transcription in progress is dropped; its outputs are only written when complete


def setup(_icon):
    _icon.visible = True
    refresh()
    threading.Thread(target=worker, name="watcher", daemon=True).start()


def main():
    global icon
    threading.excepthook = crash
    T.log.addHandler(TrayHandler(level=logging.INFO))
    menu = pystray.Menu(
        pystray.MenuItem(lambda _i: f"Status: {LABELS[state]}", None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Open transcripts", open_path(active_transcripts), default=True),
        pystray.MenuItem("Open phone inbox", open_path(T.INBOX)),
        pystray.MenuItem("Open log", open_path(T.LOG_FILE)),
        pystray.MenuItem("Check inbox now", check_now),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", quit_app),
    )
    icon = pystray.Icon("class-transcriber", IMAGES["idle"], "Class transcriber", menu)
    icon.run(setup=setup)


if __name__ == "__main__":
    main()
