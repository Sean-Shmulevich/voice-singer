"""The screen: a tiny page on this computer only, fed 30 times a second."""
from __future__ import annotations

import json
import queue
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = Path(__file__).with_name("stage.html")


class Stage:
    def __init__(self, keys: queue.Queue, allowed: str, port=0):
        self.state: dict = {}
        stage, secret = self, secrets.token_urlsafe(12)   # so no other web page can listen in or press keys

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _ok(self):
                host = self.headers.get("Host", "")
                if host != f"127.0.0.1:{stage.port}" or not self.path.startswith(f"/{secret}/"):
                    self.send_error(404)
                    return None
                return self.path[len(secret) + 2:]

            def do_GET(self):
                what = self._ok()
                if what == "":
                    body = PAGE.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif what == "live":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    try:
                        while True:
                            self.wfile.write(f"data: {json.dumps(stage.state)}\n\n".encode())
                            self.wfile.flush()
                            time.sleep(1 / 30)
                    except OSError:
                        pass
                elif what is not None:
                    self.send_error(404)

            def do_POST(self):
                what = self._ok()
                if what is None:
                    return
                k = {"space": " "}.get(what[4:], what[4:]) if what.startswith("key/") else ""
                if len(k) == 1 and k in allowed:
                    keys.put(k)
                self.send_response(204)
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/{secret}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def show(self, d, recording=False):
        """Called from the audio loop: only builds a small dict."""
        v = d.vad
        turn = "you" if not d.eng.playing else "track" if d.mode == "trade" else "both"
        sung = d.mode == "karaoke" and d.eng.playing
        if d.alone:
            w = d.song.words
            k = d.alone["word"]
            ends = k == d.song.last[w[k].line]
            lyrics = d.coach.lyrics(w[k].e + 0.3 if ends else w[k].s)      # your place, not a clock's
        elif sung:
            lyrics = d.coach.lyrics(d.eng.pos)
        elif d.paused and d.mode == "karaoke":
            lyrics = d.coach.lyrics(d.song.words[d.paused["word"]].s - 0.1)
        else:
            lyrics = None
        self.state = dict(
            lane=d.coach.lane if d.mode == "karaoke" else "", lyrics=lyrics,
            guide=round(d.coach.gain, 2) if sung else 0,
            paused=bool(d.paused), rec=recording,
            voice=round(max(0.0, min(1.0, (v.level - v.floor - 6) / 35)), 3) if v.speech and v.quiet < 20 else 0,
            hint=d.hint.text, kind=d.hint.level, streak=d.hint.streak, best=d.hint.best,
            mode=d.mode, mix=d.mix if d.mode == "acappella" else "",
            singers=d.harm.n if d.mode == "acappella" else 0, music=d.eng.playing, turn=turn,
            track=round(min(1.0, d.eng.loudness * 5), 3) if d.eng.playing else 0)
