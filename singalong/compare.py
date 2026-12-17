"""How do the karaoke lanes compare? Reads the recordings and puts them side by side.

  uv run python -m singalong.compare            every song
  uv run python -m singalong.compare happy      one song
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .takes import talking

ROOT = Path(__file__).resolve().parent.parent


def measure(take: Path, songs: Path) -> dict[str, dict]:
    """One recording -> per lane: raw counts, so several recordings can be added together."""
    info = json.loads((take / "take.json").read_text())
    f = songs / info["song"] / "song.json"
    words = None
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == info.get("words_sha256"):
        words = json.loads(f.read_text())["words"]
    out: dict[str, dict] = defaultdict(lambda: dict(takes=1, seconds=0.0, due=0, sung=0, heard=0, guide=0.0,
                                                    late=[], lost=0, takeover=0, handback=0,
                                                    alone=[], alone_due=0, alone_heard=0))
    rows, events = [], []
    for line in (take / "timeline.jsonl").read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue                       # the last line of a session that was cut off
        (events if "event" in e else rows).append(e)
    talk = talking(events)
    rows = [r for r in rows if not any(a <= r["t"] <= b for a, b in talk)]
    playing = [r for r in rows if r["song"] is not None and r["mode"].startswith("karaoke:")]
    lane_at = [(r["t"], r["mode"][8:]) for r in playing]
    heard = defaultdict(list)
    for e in events:
        if e["event"] == "heard":
            heard[e["data"]].append(e["t"])
    for a, b in zip(playing, playing[1:]):
        if b["t"] - a["t"] > 0.15 or a["mode"] != b["mode"]:
            continue
        m = out[a["mode"][8:]]
        m["seconds"] += b["t"] - a["t"]
        m["guide"] += a.get("guide", 0) * (b["t"] - a["t"])
        for j, w in enumerate(words or []):
            if a["song"] <= w["s"] < b["song"]:
                m["due"] += 1
                near = [r for r in playing if 0 <= r["t"] - a["t"] <= max(0.3, w["e"] - w["s"])]
                m["sung"] += sum(r["singing"] for r in near) > len(near) * 0.4
                m["heard"] += any(-1 < t - a["t"] < 4 for t in heard[j])
    for e in events:
        lane = next((l for t, l in reversed(lane_at) if t <= e["t"] + 0.1), None)
        if lane and e["event"] in ("lost", "takeover", "handback"):
            out[lane][e["event"]] += 1
        elif e["event"] == "solo":
            m, s = out["solo"], e["data"]
            m["alone"].append(s["seconds"])
            m["alone_due"] += s["last"] - s["first"] + 1
            m["alone_heard"] += s["heard"]
        elif lane and e["event"] == "word":
            out[lane]["late"].append(e["data"]["late"])
    return dict(out)


def add(all_: list[dict[str, dict]]) -> dict[str, dict]:
    total: dict[str, dict] = {}
    for one in all_:
        for lane, m in one.items():
            t = total.setdefault(lane, {k: [] if isinstance(v, list) else 0 for k, v in m.items()})
            for k, v in m.items():
                t[k] = t[k] + v
    return total


def table(total: dict[str, dict]) -> str:
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"
    head = ["lane", "sessions", "minutes", "words sung", "words right", "timing off", "guide level", "got lost", "took over"]
    rows = [head]
    for lane, m in sorted(total.items()):
        mins = m["seconds"] / 60
        rows.append([lane, str(m["takes"]), f"{mins:.1f}", pct(m["sung"], m["due"]), pct(m["heard"], m["sung"]),
                     f"{median(abs(x) for x in m['late']) * 1000:.0f} ms" if m["late"] else "-",
                     pct(m["guide"], 0.9 * m["seconds"]), f"{m['lost'] / mins:.1f}/min" if mins else "-",
                     f"{m['takeover']}x" if lane in ("jump", "solo") else "-"])
    w = [max(len(r[i]) for r in rows) for i in range(len(head))]
    s = total.get("solo")
    tail = [] if not s or not s["alone"] else [
        f"\non your own: {len(s['alone'])} times, {median(s['alone']):.0f} s typical, {max(s['alone']):.0f} s longest, "
        f"{pct(s['alone_heard'], s['alone_due'])} of those words right"]
    return "\n".join("  ".join(c.ljust(n) for c, n in zip(r, w)).rstrip() for r in rows) + "".join(tail)


def main():
    ap = argparse.ArgumentParser(prog="singalong.compare", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", nargs="?", help="only songs whose name contains this")
    ap.add_argument("--takes", type=Path, default=ROOT / "takes")
    ap.add_argument("--songs", type=Path, default=ROOT / "songs")
    a = ap.parse_args()
    want = (a.song or "").lower().replace(" ", "_")
    got = [measure(p.parent, a.songs) for p in sorted(a.takes.glob("*/take.json"))
           if want in json.loads(p.read_text())["song"].lower()]
    total = add(got)
    if not total:
        print("No karaoke recordings yet. Sing something, then try again.")
        return
    print(table(total))
    print("\nwords right = of the words you sang, how many the recogniser heard as the lyric. It misses some real"
          "\nsinging, so compare lanes with each other, on the same song, not with 100%.")


if __name__ == "__main__":
    main()
