"""One-off, offline: your recording -> band, lead and backing stems, chords and word timings. Everything stays in the song's folder.

  uv run --group prepare python -m singalong.prepare songs/life_is_a_highway.mp3
  ... --lyrics words.txt     align your own text (one sung line per row) instead of transcribing
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .harmony import analyse
from .song import SR, decode, norm


def separate(src: Path, out: Path, model: str):
    if (out / "vocals.wav").exists() and (out / "instrumental.wav").exists():
        print("stems: already there")
        return
    print("stems: separating vocals from band...")
    tmp = out / "demucs"
    subprocess.run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", model, "-o", str(tmp), str(src)],
                   check=True)
    made = tmp / model / src.stem
    shutil.move(made / "vocals.wav", out / "vocals.wav")
    shutil.move(made / "no_vocals.wav", out / "instrumental.wav")
    shutil.rmtree(tmp)


def split_singers(out: Path, model: str, cache: Path):
    """Vocal stem -> backing.wav. The lead is simply the rest, so the two always add up exactly."""
    if (out / "backing.wav").exists():
        print("singers: already split")
        return
    print("singers: separating lead from backing...")
    from audio_separator.separator import Separator
    tmp = out / "singers"
    sep = Separator(output_dir=str(tmp), model_file_dir=str(cache), log_level=30)
    sep.load_model(model_filename=model)
    sep.separate(str(out / "vocals.wav"), {"Vocals": "lead", "Instrumental": "backing"})
    shutil.move(tmp / "backing.wav", out / "backing.wav")
    shutil.rmtree(tmp)


def transcribe(vocals: Path, lyrics: Path | None, model: str) -> list[dict]:
    import stable_whisper
    m = stable_whisper.load_model(model)
    if lyrics:
        text = "\n".join(l.strip() for l in lyrics.read_text().splitlines() if l.strip())
        r = m.align(str(vocals), text, language="en", original_split=True)
    else:
        r = m.transcribe(str(vocals), language="en", condition_on_previous_text=False)
    words, line = [], 0
    for seg in r.segments:
        got = [dict(text=w.word.strip(), s=float(w.start), e=float(w.end), line=line)
               for w in seg.words if norm(w.word)]
        if got:
            words += got
            line += 1
    return words if lyrics else split_lines(words)


def split_lines(words: list[dict], gap=0.55, longest=9) -> list[dict]:
    """Break where the singer breathes; halve anything still too long at its widest gap."""
    groups, cur = [], []
    for i, w in enumerate(words):
        if cur and (w["s"] - cur[-1]["e"] > gap or (w["line"] != cur[-1]["line"] and len(cur) >= 4)):
            groups.append(cur)
            cur = []
        cur.append(w)
    groups.append(cur)

    def halve(g):
        if len(g) <= longest:
            return [g]
        k = max(range(3, len(g) - 2), key=lambda i: (g[i]["s"] - g[i - 1]["e"]) - 0.01 * abs(i - len(g) / 2))
        return halve(g[:k]) + halve(g[k:])
    out = []
    for n, g in enumerate(h for g in groups for h in halve(g)):
        out += [{**w, "line": n} for w in g]
    return out


def refine(words: list[dict], vocals: np.ndarray) -> list[dict]:
    """Whisper's times are loose. Move each start to the quietest instant just before the word, and let
    held notes at line ends ring out until the voice really stops."""
    hop = SR // 200  # 5 ms
    mono = vocals.mean(1)
    env = np.sqrt(np.mean(mono[:len(mono) // hop * hop].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    env = np.convolve(env, np.ones(3) / 3, "same")
    quiet = np.percentile(env, 95) * 0.03
    out = [dict(w) for w in words]
    for i, w in enumerate(out):
        lo = int((w["s"] - 0.10) * 200)
        if i:
            lo = max(lo, int(out[i - 1]["s"] * 200) + 8)
        hi = int(min(w["s"] + 0.10, w["e"]) * 200)
        lo = max(0, lo)
        if hi - lo > 2:
            seg = env[lo:hi]
            # Latest near-silent instant if there is one, otherwise the dip between words.
            still = np.flatnonzero(seg < quiet)
            w["s"] = (lo + (int(still[-1]) if len(still) else int(np.argmin(seg)))) / 200
    for i, w in enumerate(out):
        nxt = out[i + 1]["s"] if i + 1 < len(out) else len(env) / 200
        w["e"] = min(max(w["e"], w["s"] + 0.05), nxt)
        if i + 1 == len(out) or out[i + 1]["line"] != w["line"]:
            k = int(w["e"] * 200)
            while k < len(env) and k / 200 < min(nxt, w["e"] + 2.5) and env[k] > quiet:
                k += 1
            w["e"] = k / 200
        w["s"], w["e"] = round(w["s"], 3), round(w["e"], 3)
    return out


def main():
    ap = argparse.ArgumentParser(prog="singalong.prepare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--lyrics", type=Path, help="your own lyric text, one sung line per row")
    ap.add_argument("--out", type=Path, help="default: a folder named after the recording, beside it")
    ap.add_argument("--whisper", default="large-v3-turbo")
    ap.add_argument("--demucs", default="htdemucs")
    ap.add_argument("--singers-model", default="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt")
    ap.add_argument("--again", action="store_true", help="redo the words even if they're already there")
    a = ap.parse_args()
    if not a.recording.exists():
        sys.exit(f"no such file: {a.recording}")
    # Heavy jobs on this Mac queue through media-slot.
    if shutil.which("media-slot") and not os.environ.get("SINGALONG_SLOT"):
        os.environ["SINGALONG_SLOT"] = "1"
        os.execvp("media-slot", ["media-slot", "--label", "singalong prepare", "--", sys.executable, "-m",
                                 "singalong.prepare", *sys.argv[1:]])
    out = a.out or a.recording.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    separate(a.recording, out, a.demucs)
    split_singers(out, a.singers_model, Path(__file__).resolve().parent.parent / "models" / "singers")
    harmony = analyse(decode(out / "instrumental.wav"))
    if (out / "song.json").exists() and not (a.lyrics or a.again):
        data = json.loads((out / "song.json").read_text())   # keep the words, including hand edits
        (out / "song.json").write_text(json.dumps({**data, "harmony": harmony}, indent=1))
        print("done: kept the words already there")
        return
    print("words: " + ("aligning your lyric..." if a.lyrics else "transcribing with word times..."))
    words = transcribe(out / "vocals.wav", a.lyrics, a.whisper)
    if not words:
        sys.exit("no words found")
    words = refine(words, decode(out / "vocals.wav"))
    (out / "song.json").write_text(json.dumps({"words": words, "harmony": harmony}, indent=1))
    print(f"done: {len(words)} words in {words[-1]['line'] + 1} lines -> {out}/song.json")


if __name__ == "__main__":
    main()
