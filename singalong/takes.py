"""Keeps every performance, so it can be studied: what was sung, and where in the song each part was.

takes/2026-12-16_181500_happy_together/
  voice.flac      the singer, with the song cancelled out of the mic
  mic.flac        the microphone exactly as it was
  timeline.jsonl  ten times a second: where the song was and whether they were singing; plus each event
  take.json       the summary: every sung part, with its time in the recording and its place in the song

Both recordings and every time start at the same moment. It all stays on this computer.
"""
from __future__ import annotations

import hashlib
import json
import queue
import shutil
import subprocess
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from .song import SR

BLOCK_S = 0.01
HELD = 300
KEEP_FREE = 1_000_000_000     # never fill the disk: stop recording with 1 GB left


class Take:
    def __init__(self, root: Path, song_dir: Path, song, d, io_delay=0.0, now: datetime | None = None):
        now = now or datetime.now()
        self.song, self.d, self.io = song, d, io_delay
        name = f"{now:%Y-%m-%d_%H%M%S}_{song_dir.name}"
        self.dir = next(p for p in (root / (name + s) for s in ("", *(f"_{i}" for i in range(2, 99)))) if not p.exists())
        self.dir.mkdir(parents=True)
        words = song_dir / "song.json"
        self.info = dict(version=1, song=song_dir.name, started=now.astimezone().isoformat(timespec="seconds"),
                         audio_delay=round(io_delay, 4), sample_rate=SR,
                         # word numbers below only mean something against this exact word file
                         words_sha256=hashlib.sha256(words.read_bytes()).hexdigest() if words.exists() else None)
        (self.dir / "take.json").write_text(json.dumps({**self.info, "finished": False}, indent=1))
        self.n, self.seen, self.rows, self.events = 0, len(d.log), [], []
        self.t0 = d.t
        self.strum = 0
        self.failed: str | None = None
        self.held: deque = deque()        # the last 3 s of a pause, kept only if it turns into singing
        self.q: queue.Queue = queue.Queue()
        self.enc = [self._encoder(f) for f in ("voice.flac", "mic.flac")]
        self.lines = open(self.dir / "timeline.jsonl", "w")
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _encoder(self, name):
        # Its own session, so Ctrl-C or closing the window doesn't kill it before it has finished the file.
        return subprocess.Popen(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                                 "-c:a", "flac", str(self.dir / name)], stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    # ---- audio loop: only looks and queues
    def feed(self, mic: np.ndarray):
        """Call right after Director.feed(), with the same block of microphone."""
        d = self.d
        at = round(self.n * BLOCK_S, 2)
        self.n += 1
        text = []
        for t, kind, data in d.log[self.seen:]:
            e = dict(t=round((t - self.t0 - 1) * BLOCK_S, 2), event=kind, data=data)
            self.events.append(e)
            text.append(e)
        self.seen = len(d.log)
        if self.n % 10 == 1:
            pos = d.eng.pos if d.eng.playing else None
            row = dict(t=at, song=None if pos is None else round(pos, 3), singing=self._singing(),
                       mode=d.mode + (":" + d.mix if d.mode == "acappella" else ""),
                       speed=round(d.eng.rate, 3), hint=d.hint.level)
            if d.mode == "karaoke":
                c = d.coach
                row.update(mode="karaoke:" + c.lane, guide=round(c.gain, 2), know=round(c.know, 2), words=round(c.words, 2))
            self.rows.append(row)
            text.append(row)
        if not self.failed:
            self.held.append((np.asarray(d.ears.clean), mic, text))
            # Paused means they are talking to somebody, and that is none of our business: write silence.
            # The last 3 s wait, because the words that bring the song back are in there.
            while self.held and (not d.paused or len(self.held) > HELD):
                self._put(self.held.popleft(), quiet=bool(d.paused))

    def _put(self, item, quiet=False):
        voice, mic, text = item
        self.q.put((np.zeros(len(voice)), np.zeros(len(mic)), text) if quiet else item)

    def _singing(self) -> bool:
        if self.d.eng.cueing:
            self.strum = self.n + 50          # our own opening strum, still ringing in the room: not them
        return self.n > self.strum and bool(self.d.vad.speech and self.d.vad.quiet < 20)

    # ---- writer thread
    def _write(self):
        k = 0
        while (item := self.q.get()) is not None:
            if self.failed:
                continue
            try:
                *audio, text = item
                for p, x in zip(self.enc, audio):
                    p.stdin.write((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
                for e in text:
                    self.lines.write(json.dumps(e, default=float) + "\n")
                k += 1
                if k % 500 == 0:
                    self.lines.flush()
                    if shutil.disk_usage(self.dir).free < KEEP_FREE:
                        self.failed = "the disk is nearly full"
            except (OSError, ValueError) as e:
                self.failed = str(e) or type(e).__name__

    def close(self) -> dict | None:
        """Finish the files. Returns the summary, or None if nobody sang (nothing is kept)."""
        while self.held:
            self._put(self.held.popleft(), quiet=True)
        self.q.put(None)
        self.thread.join(20)
        for p in self.enc:
            try:
                p.stdin.close()
            except OSError:
                pass
            p.wait(20)
        try:
            self.lines.close()
        except OSError as e:
            self.failed = self.failed or str(e)
        parts = sung_parts(self.rows, self.events, self.song, self.io)
        sung = round(sum(p["to"] - p["from"] for p in parts), 1)
        if sung < 1:
            shutil.rmtree(self.dir)
            return None
        out = {**self.info, "finished": True, "stopped_early": self.failed, "seconds": round(self.n * BLOCK_S, 1),
               "seconds_sung": sung, "parts": parts}
        try:
            (self.dir / "take.json").write_text(json.dumps(out, indent=1, default=float))
        except OSError as e:
            out["stopped_early"] = self.failed = self.failed or str(e)
        return out


def sung_parts(rows: list[dict], events: list[dict], song, io=0.0) -> list[dict]:
    """Each stretch of singing: from/to are seconds into the recording, song_from/song_to seconds into the song.

    'how' says where the song place came from: 'playing' (the music was running), 'matched' (nothing was playing,
    so the words placed it), or 'unknown' (talking, or words it couldn't place)."""
    runs: list[list[dict]] = []
    talk = talking(events)
    for r in rows:
        if not r["singing"] or any(a <= r["t"] <= b for a, b in talk):
            continue
        last = runs[-1][-1] if runs else None
        if last and r["t"] - last["t"] < 0.45 and (r["song"] is None) == (last["song"] is None) and r["mode"] == last["mode"]:
            runs[-1].append(r)
        else:
            runs.append([r])
    out = []
    for i, run in enumerate(runs):
        a, b = run[0]["t"], round(run[-1]["t"] + 0.1, 2)
        p = {"from": a, "to": b, "mode": run[0]["mode"], "how": "unknown", "song_from": None, "song_to": None}
        if run[0]["song"] is not None:
            # They sing to what they HEAR, which left here one audio delay ago.
            p.update(how="playing", song_from=round(run[0]["song"] - io, 2), song_to=round(run[-1]["song"] + 0.1 - io, 2))
        else:
            nxt = runs[i + 1][0]["t"] if i + 1 < len(runs) else 1e9
            got = [e["data"] for e in events if e["event"] == "placed" and a <= e["t"] <= min(b + 1.5, nxt + 0.2)]
            if got:
                first, last = min(g[0] for g in got), max(g[1] for g in got)
                p.update(how="matched", song_from=song.words[first].s, song_to=song.words[last].e)
        if p["song_from"] is not None:
            mid = [k for k, w in enumerate(song.words) if w.e > p["song_from"] and w.s < p["song_to"]]
            if mid:
                p["words"], p["lines"] = [mid[0], mid[-1]], [song.words[mid[0]].line, song.words[mid[-1]].line]
        timed = [e["data"] for e in events if e["event"] == "word" and a - 0.2 <= e["data"]["t"] <= b + 0.2]
        if timed:
            p["timed_words"] = timed      # t: seconds into the recording; late: seconds behind the song (- = ahead)
        out.append(p)
    return out


def talking(events: list[dict]) -> list[tuple[float, float]]:
    """When they were talking instead of singing: (from, to) in seconds, up to 3 s before the song came back."""
    out = []
    for e in events:
        if e["event"] == "paused":
            out.append((e["t"] - e["data"]["talking"], 1e9))
        elif e["event"] in ("resumed", "together") and out and out[-1][1] == 1e9:
            out[-1] = (out[-1][0], e["t"] - HELD * BLOCK_S)
    return out


def folder_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0
