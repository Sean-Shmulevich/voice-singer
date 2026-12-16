"""Decides who sings. Plain rules, driven one 10 ms block at a time, so it is fast and testable."""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from .ears import BLOCK, Ears, Recogniser, Vad
from .engine import Engine
from .match import Matcher
from .song import SR, Song

FLUSH = 10          # quiet blocks before asking the recogniser what it has (100 ms)
HOLD_LINE_END = 12  # you finished a line: come straight in (120 ms)
HOLD_MID_LINE = 26  # you stopped mid-line: allow a breath (260 ms)
HOLD_LOST = 70      # couldn't place you: wait, then forget it
MIN_ANSWER = 0.7    # if less than this is left of the line, carry on through the next one
PARTIAL_LAG = 0.13  # typical delay of a recogniser partial

COMMANDS = {
    "now you": "now_you", "now me": "now_you", "my turn": "now_you", "let me sing": "now_you",
    "your turn": "your_turn", "take it away": "your_turn", "take turns": "trade",
    "sing it with me": "duet", "sing with me": "duet", "sing along with me": "duet",
    "karaoke mode": "karaoke", "just the band": "karaoke", "just the music": "karaoke",
    "just the instrumental": "karaoke",
    "just the vocals": "acappella", "no band": "acappella", "without the band": "acappella",
    "bring back the band": "full", "with the band": "full", "mix it up": "auto",
    "from the top": "top", "start over": "top", "stop the music": "stop", "stop singing": "stop",
}


class Director:
    def __init__(self, song: Song, engine: Engine, model, *, mode="trade", style="auto", aec=True,
                 denoise=True, balance: float | None = -3.0, io_delay=0.0, guide=True, say=print, seed=None):
        self.song, self.eng, self.say = song, engine, say
        self.mode, self.style, self.guide = mode, style, guide
        self.io_delay = io_delay                       # speaker + mic latency, seconds
        self.rng = random.Random(seed)
        self.matcher = Matcher([w.key for w in song.words], [w.line for w in song.words])
        vocab = [k for k in sorted({w.key for w in song.words}) if k]
        lyric = " " + " ".join(w.key for w in song.words) + " "
        # A phrase that is also in the lyric can't be a command: singing it would trigger it.
        self.commands = {p: c for p, c in COMMANDS.items() if f" {p} " not in lyric}
        self.clashes = [p for p in COMMANDS if p not in self.commands]
        vocab += list(self.commands)
        self.rec = Recogniser(model, vocab)
        self.timer = Recogniser(model, vocab, timed=True)
        self.ears = Ears(aec, denoise)
        self.balance = balance      # recorded singer relative to you at the mic, dB (None = off)
        self.my_pow = 0.0           # your voice at the mic, smoothed
        self.usual_pow = 0.0
        self.vad = Vad()
        self.t = 0                  # blocks processed
        self.expect = 0             # next lyric word
        self.heard: list[str] = []  # this turn's words
        self.turn_in_song = False   # this turn began while we were singing
        self.flushed = False
        self.match = None
        self.peeked: tuple = ([], False)
        self.joined: list = []
        self.was_playing = False
        self.sang = (0, -1)         # word range of our last answer
        self.last_acappella = False
        self.you: deque = deque(maxlen=16)   # (when, song time - wall time) for words you sang
        self.timer_t0 = self.timer_fed0 = self.timer_fed = 0
        self.timed_done = 0
        self.last_voice = -10_000
        self.vox_on = True
        self.cmd_until = 0
        self.pending: str | None = None   # what to do when playback reaches the line break
        self.log: list[tuple] = []        # (block, event, data): used by tests and --debug

    # ------------------------------------------------------------ per 10 ms
    def feed(self, mic: np.ndarray, ref: np.ndarray):
        self.t += 1
        x = self.ears(mic, ref)
        residual = self.ears.residual
        was = self.vad.speech
        loud = self.vad.feed(x, residual)
        if self.vad.speech and not was:
            self.turn_in_song = self.eng.playing
            self.flushed = False
        if loud:
            self.last_voice = self.t
            self.flushed = False
            self._balance(float(np.mean(x ** 2)))
        done = self.rec.feed(x)
        if done:
            self.heard += done
        words = self.heard + self.rec.partial

        if self._command(words):
            return
        playing = self.eng.playing
        if self.was_playing and not playing:
            self._song_paused()
        self.was_playing = playing

        if self.mode == "trade":
            if not playing:
                self._listen()
            elif self.vad.speech and self.vad.quiet > HOLD_LOST:
                self._forget()
        else:
            if playing:
                self._follow(x)
            elif self.mode == "duet":
                self._join(words)
            if self.vad.speech and self.vad.quiet > HOLD_LOST:
                self._forget()
        if not self.vad.speech and self.rec.n > 16000 * 2 and not self.rec.partial:
            self.rec.reset()  # don't drag silence around

    def _balance(self, p: float):
        """Keep the recorded singer level with you. Nothing is calibrated by hand: the echo canceller
        tells us how loud the recording arrives at your mic, and that is compared with your voice."""
        if self.balance is None or not self.vad.speech:
            return
        p = max(0.0, p - 10 ** (self.vad.floor / 10))
        if p < 0.1 * self.my_pow:
            self.my_pow *= 0.999   # tails and breaths don't count, but do come down if you get quieter
            return
        self.my_pow = p if not self.my_pow else self.my_pow + 0.015 * (p - self.my_pow)
        self.usual_pow = p if not self.usual_pow else self.usual_pow + 0.0007 * (p - self.usual_pow)
        heard = self.ears.aec.gain * self.eng.vocal_pow if self.ears.aec else 0.0
        if heard > 3 * 10 ** (self.vad.floor / 10):
            want = np.sqrt(self.my_pow * 10 ** (self.balance / 10) / heard)
        else:
            # Headphones: the mic can't hear the song, so just follow how loud you are for you.
            want = (self.my_pow / (self.usual_pow + 1e-12)) ** 0.25
        want = float(np.clip(want, 0.3, 2.0))
        # The band moves half as far (in dB), so the mix keeps its body.
        self.eng.level = np.array([want, np.sqrt(want)])

    # ------------------------------------------------------------ trading lines
    def _listen(self):
        v = self.vad
        if not v.speech or v.quiet < FLUSH:
            return
        # Noise hides soft consonants, so a 'gap' in a car has to be a bit longer to count.
        slack = int(8 * self.ears.noisy)
        if not self.flushed:
            # A peek that leaves the recogniser alone: did they reach the end of a line?
            if v.quiet < (HOLD_LINE_END if self._peek() else HOLD_MID_LINE) + slack:
                return
            # Decision time: make it commit to everything it has heard (about 1 ms).
            self.flushed = True
            self.heard += self.rec.flush()
            if self._command(self.heard):
                return
            self.match = self.matcher.find(self.heard, self.expect)
            if self.match and self.turn_in_song and self.sang[0] <= self.match.end <= self.sang[1]:
                self._forget()  # that was our own line (or them singing along with it)
                return
        m = self.match
        if m is None:
            if v.quiet >= HOLD_LOST:
                if len([w for w in self.heard if w != "[unk]"]) >= 2:
                    self.say("  (couldn't place that - try a few more words)")
                self._forget()
        elif v.quiet >= (HOLD_LINE_END if self._ends_line(m.end) else HOLD_MID_LINE) + slack:
            self._answer(m.end + 1, wait=v.quiet * 10)

    def _ends_line(self, i: int) -> bool:
        return i == self.song.last[self.song.words[i].line]

    def _peek(self) -> bool:
        words = self.heard + self.rec.partial
        if words != self.peeked[0]:
            m = self.matcher.find(words, self.expect)
            self.peeked = (words, bool(m) and self._ends_line(m.end))
        return self.peeked[1]

    def _answer(self, i: int, wait=0):
        song = self.song
        if i >= len(song.words):
            self.say("  that's the whole song! Start again whenever you like.")
            self.expect = 0
            self._forget()
            return
        line = song.words[i].line
        start = song.onset(i)
        stop_i = song.last[line]
        if song.words[stop_i].e - start < MIN_ANSWER and line + 1 < len(song.lines):
            if song.words[song.first[line + 1]].s - song.words[stop_i].e < 1.5:
                stop_i = song.last[line + 1]
        band = 1.0
        if self.style == "acappella" or (self.style == "auto" and not self.last_acappella
                                         and self.rng.random() < 0.4):
            band = 0.0
        self.last_acappella = band == 0.0
        self.eng.play(start, 1.0, band, *self._break_after(stop_i))
        self.sang, self.expect = (i, stop_i), stop_i + 1
        self.log.append((self.t, "answer", (i, stop_i, wait)))
        tag = "a cappella" if band == 0 else "full band"
        self.say(f"  ♪ [{tag}] {' '.join(w.text for w in song.words[i:stop_i + 1])}")
        self._forget()

    def _break_after(self, i: int) -> tuple[float, float]:
        """(stop time, fade) just after word i, never touching the next word."""
        e = self.song.words[i].e
        nxt = self.song.words[i + 1].s if i + 1 < len(self.song.words) else e + 2
        stop = max(e, min(e + 0.18, nxt - 0.02))
        return stop, max(0.04, min(0.18, stop - e + 0.04))

    def _forget(self):
        self.heard, self.match, self.flushed = [], None, False
        self.vad.speech, self.turn_in_song = False, False
        self.rec.reset()

    def _song_paused(self):
        if self.pending == "trade":
            self.pending = None
            self.mode = "trade"
        self.log.append((self.t, "listening", self.expect))
        self.you.clear()
        if self.eng.pos >= self.eng.n / SR - 0.1:
            self.expect = 0
        if self.mode == "trade":
            self.say("  your line...")

    # ------------------------------------------------------------ singing together
    def _join(self, words: list[str]):
        """Duet, nothing playing yet: as soon as we know where you are, come in beside you."""
        if len(words) < 3 or words == self.joined:
            return
        self.joined = list(words)
        m = self.matcher.find(words, self.expect)
        if m and m.n >= 3:
            at = self.song.words[m.end].e + PARTIAL_LAG + self.io_delay
            self._start_together(at)

    def _start_together(self, at: float):
        karaoke = self.mode == "karaoke"
        self.vox_on = not karaoke
        self.eng.play(at, 0.0 if karaoke else 0.9, 1.0)
        self.was_playing = True
        self.last_voice = self.t
        self._restart_timer()
        self.you.clear()
        self.log.append((self.t, "together", at))
        self.shown = -1

    def _restart_timer(self):
        # Vosk's word times count all audio it was ever fed, straight through resets.
        self.timer.reset()
        self.timer_t0, self.timer_fed0, self.timed_done = self.t, self.timer_fed, 0

    def _follow(self, x: np.ndarray):
        pos = self.eng.pos
        cur = self.song.word_at(pos)
        line = self.song.words[cur].line
        self.expect = cur
        # Show each line slightly ahead of time.
        ahead = self.song.words[self.song.word_at(pos + 0.6)].line
        if ahead != getattr(self, "shown", -1):
            self.shown = ahead
            self.say(f"  {'🎤' if self.mode == 'karaoke' else '♫'} {self.song.line_text(ahead)}")

        done = self.timer.feed(x)
        self.timer_fed += 1
        words = done if done is not None else self.timer.partial[:-1]  # the newest may still change
        if len(words) > self.timed_done:
            self._measure(words, self.timed_done)
            self.timed_done = len(words)
        if done is not None or self.t - self.timer_t0 > 3000:
            self._restart_timer()
        self._steer()

        if self.mode == "karaoke" and self.guide:
            # Lead vocal as a safety net: in if you've gone quiet while there are words to sing.
            singing = self.song.words[cur].s <= pos <= self.song.words[cur].e + 0.3
            lost = self.t - self.last_voice > 180
            if lost and singing and not self.vox_on:
                self.vox_on = True
                self.eng.fade_to(0.6, 1.0, 0.25)
                self.log.append((self.t, "guide_on", line))
            elif self.vox_on and self.t - self.last_voice < 5 and self.vad.speech:
                self.vox_on = False
                self.eng.fade_to(0.0, 1.0, 0.4)
                self.log.append((self.t, "guide_off", line))

    def _measure(self, words: list, new_from: int):
        """Compare when you sang each word with when the song did."""
        for k in range(new_from, len(words)):
            word, start = words[k]
            if word == "[unk]":
                continue
            when = (self.timer_t0 - self.timer_fed0) * BLOCK / SR + start
            at = self.eng.pos_at((when - self.io_delay) * SR)
            if at is None:
                continue
            ctx = [w for w, _ in words[max(0, k - 3):k + 1]]
            here = self.song.word_at(at)
            best = None
            for j in range(max(0, here - 6), min(len(self.song.words), here + 7)):
                if self.song.words[j].key != word:
                    continue
                agree = sum(1 for d in range(1, len(ctx)) if j - d >= 0
                            and self.song.words[j - d].key == ctx[-1 - d])
                err = self.song.words[j].s - at
                rank = (agree, -abs(err))
                if best is None or rank > best[0]:
                    best = (rank, err)
            if best and abs(best[1]) < 1.5:
                self.you.append((when, at + best[1] - when))
                self.log.append((self.t, "err", best[1]))

    def _steer(self):
        """Nudge speed so the song lands where you are. The band moves less in karaoke.

        Your words give a line: where you are in the song, and how fast you're going. Comparing that
        with playback NOW (not when the word was heard) is what stops it overshooting."""
        if self.t % 10:
            return
        span = 0.06 if self.mode == "karaoke" else 0.18
        want = 1.0
        if len(self.you) >= 3 and self.t - self.last_voice < 400:
            now = self.t * BLOCK / SR
            when, off = np.array(self.you).T
            dt = when - when.mean()
            # Pace, held towards 'normal' until there is enough singing to be sure of it.
            slope = float(np.clip((dt * (off - off.mean())).sum() / ((dt ** 2).sum() + 12.0), -0.15, 0.15))
            fresh = off - slope * (when - now)
            err = float(np.median(fresh)) + now - (self.eng.pos - self.io_delay)
            want = 1.0 + slope + float(np.clip(0.35 * err, -0.12, 0.12))
        want = float(np.clip(want, 1 - span, 1 + span))
        self.eng.rate += float(np.clip(want - self.eng.rate, -0.02, 0.02))

    # ------------------------------------------------------------ spoken (or typed) commands
    def _command(self, words: list[str]) -> bool:
        if self.t < self.cmd_until or len(words) < 2:
            return False
        tail = " " + " ".join(words[-6:]) + " "
        for phrase in sorted(self.commands, key=len, reverse=True):
            if f" {phrase} " in tail:
                self.do(self.commands[phrase])
                return True
        return False

    def do(self, cmd: str):
        eng, song = self.eng, self.song
        self.log.append((self.t, "command", cmd))
        self.say(f"  » {cmd.replace('_', ' ')}")
        self.cmd_until = self.t + 60
        self._forget()
        if cmd == "now_you":
            if self.mode == "karaoke":
                self.vox_on = False
                eng.fade_to(0.0, 1.0, 0.3)
            elif eng.playing:
                # Leave at the line break, not mid-phrase.
                cur = song.word_at(eng.pos + 0.05)
                last = song.last[song.words[cur].line]
                if song.words[last].e < eng.pos + 0.1 and last + 1 < len(song.words):
                    eng.halt(0.15)
                else:
                    eng.set_stop(*self._break_after(last))
                self.expect = last + 1
                self.sang = (song.first[song.words[cur].line], last)
                self.pending = "trade"
            else:
                self.mode = "trade"
        elif cmd == "your_turn":
            self.mode, self.pending = "trade", None
            if not eng.playing:
                self._answer(min(self.expect, len(song.words) - 1))
        elif cmd == "trade":
            self.mode = "trade"
            if eng.playing:
                self.do("now_you")
        elif cmd in ("duet", "karaoke"):
            self.mode, self.pending = cmd, None
            self.vox_on = cmd == "duet"
            if eng.playing:
                eng.set_stop(None)
                eng.fade_to(0.9 if self.vox_on else 0.0, 1.0, 0.25)
                self._restart_timer()
            else:
                i = self.expect if self.expect < len(song.words) else 0
                first = song.words[song.first[song.words[i].line]].s
                # A run-up so you can come in together: none of the previous line's words.
                self._start_together(max(0.0, first - (3.0 if cmd == "karaoke" else 1.5)))
                self.vox_on = cmd == "duet"
        elif cmd in ("acappella", "full", "auto"):
            self.style = cmd
            if eng.playing and self.mode != "karaoke":
                eng.fade_to(1.0, 0.0 if cmd == "acappella" else 1.0, 0.15)
        elif cmd == "top":
            self.expect = 0
            if self.mode == "trade":
                eng.halt(0.1)
            else:
                self._start_together(max(0.0, song.words[0].s - 3.0))
        elif cmd == "stop":
            eng.halt(0.25)
            self.mode, self.pending = "trade", None
