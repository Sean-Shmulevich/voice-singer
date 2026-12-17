"""Decides who sings. Plain rules, driven one 10 ms block at a time, so it is fast and testable."""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from .attention import LATE, Attention
from .chorus import pick, spots
from .coach import LANES, NAMES, Coach
from .ears import BLOCK, Ears, Recogniser, Vad
from .engine import Engine
from .harmony import Chords, Harmoniser
from .hints import Prompter
from .match import Matcher, similar
from .song import SR, Song

FLUSH = 10          # quiet blocks before asking the recogniser what it has (100 ms)
HOLD_LINE_END = 12  # you finished a line: come straight in (120 ms)
HOLD_MID_LINE = 26  # you stopped mid-line: allow a breath (260 ms)
HOLD_LOST = 70      # couldn't place you: wait, then forget it
MIN_ANSWER = 0.7    # if less than this is left of the line, carry on through the next one
PARTIAL_LAG = 0.13  # typical delay of a recogniser partial

# The solo lane: the record plays until you come in, then leaves you to it.
DIP = 0.4           # volume while we make sure it's you and not a cough
OVER = 15           # blocks of your voice before it dips
DOUBT = 250         # this long without the song's words: not singing, so back up
OVERDUE = 1.0       # seconds your next word may be late before the record comes back
INTERLUDE = 2.5     # a longer gap than this is the band's: it comes back to play it

COMMANDS = {
    "now you": "now_you", "now me": "now_you", "my turn": "now_you", "let me sing": "now_you",
    "your turn": "your_turn", "take it away": "your_turn", "take turns": "trade",
    "sing it with me": "duet", "sing with me": "duet", "sing along with me": "duet",
    "karaoke mode": "karaoke", "just the band": "karaoke", "just the music": "karaoke",
    "just the instrumental": "karaoke",
    "choir mode": "acappella", "harmonize with me": "acappella",
    "just me": "solo", "backing singers": "backing", "everyone in": "everyone", "everybody in": "everyone",
    "next mix": "next_mix", "one singer": "singers_1", "two singers": "singers_2",
    "three singers": "singers_3", "four singers": "singers_4",
    "just the vocals": "noband", "no band": "noband", "without the band": "noband",
    "bring back the band": "full", "with the band": "full", "mix it up": "auto",
    "show the words": "lane_gentle", "fade the words": "lane_letgo", "let me jump in": "lane_jump",
    "hide the words": "lane_memory", "solo mode": "lane_solo", "new spot": "spot",
    "keep going": "resume", "where were we": "resume",
    "from the top": "top", "start over": "top", "stop the music": "stop", "stop singing": "stop",
}


# The a cappella mixes, in the order the one button steps through them.
#            lead, band, backing
MIXES = {"solo": (0.0, 0.0, 0.0), "backing": (0.0, 0.0, 1.0), "everyone": (0.85, 0.0, 1.0)}
MIX_NAMES = {"solo": "just you + your harmonies", "backing": "you + the backing singers",
             "everyone": "everyone: lead, backing and you"}


class Director:
    def __init__(self, song: Song, engine: Engine, model, *, mode="trade", style="auto", aec=True,
                 denoise=True, balance: float | None = -3.0, io_delay=0.0, guide=True, singers=3, hints="both", lane="gentle", say=print, seed=None):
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
        # A second opinion that has never heard of commands: it settles 'singing or telling me something?'
        self.witness = Recogniser(model, vocab)
        self.saw: list[str] = []
        self.keys = [w.key for w in song.words]
        vocab = vocab + list(self.commands)
        self.rec = Recogniser(model, vocab)
        self.timer = Recogniser(model, vocab, timed=True)
        self.ears = Ears(aec, denoise)
        self.balance = balance      # recorded singer relative to you at the mic, dB (None = off)
        self.my_pow = 0.0           # your voice at the mic, smoothed
        self.usual_pow = 0.0
        self.vad = Vad()
        self.harm = Harmoniser(Chords(song.chords), singers)
        self.mix = "solo"
        self.hint = Prompter(song, hints)
        self.coach = Coach(song, lane, guide)
        self.focus = Attention()          # singing, or talking to somebody?
        self.paused: dict | None = None   # you started talking: where to pick up again
        self.before = None                # how well you knew it when you last sang
        self.spots = spots(song)          # solo lane: lines of the chorus to start from
        self.spot: int | None = None      # about to start there (it waits for the opening strum)
        self.last_spot: int | None = None
        self.alone: dict | None = None    # solo lane: the record has stopped and you are singing
        self.over = 0                     # blocks of your voice over the record
        self.stopped = False              # "stop" mid-phrase: don't answer the rest of that phrase
        self.lately: deque = deque([np.zeros(160)], maxlen=12)    # the last 0.12 s of cleaned mic
        self.louds: deque = deque(maxlen=15)
        self.soloed = False               # you came in since the last spot
        self.turn_at = 0                  # block when it became your turn
        self.handed = False               # we sang, and now it's your line
        self.at_word: int | None = None   # last word you sang with nothing playing
        self.place: tuple | None = None   # (block, song time): where you are when nothing is playing
        self.t = 0                  # blocks processed
        self.expect = 0             # next lyric word
        self.heard: list[str] = []  # this turn's words
        self.turn_in_song = False   # this turn began while we were singing
        self.flushed = False
        self.match = None
        self.peeked: tuple = ([], False)
        self.joined: list = []
        self.was_playing = False
        self.taking_part = 1.0
        self.hush = 0              # no harmonies before this block (the opening strum is still ringing)
        self.sang = (0, -1)         # word range of our last answer
        self.last_acappella = False
        self.you: deque = deque(maxlen=16)   # (when, song time - wall time) for words you sang
        self.timer_t0 = self.timer_fed0 = self.timer_fed = 0
        self.timed_done = 0
        self.last_voice = -10_000
        self.vox_on = True
        self.cmd_until = 0
        self.maybe: tuple = ("", 0)       # a command we think we hear, and since when
        self.pending: str | None = None   # what to do when playback reaches the line break
        self.log: list[tuple] = []        # (block, event, data): used by tests and --debug

    # ------------------------------------------------------------ per 10 ms
    def feed(self, mic: np.ndarray, ref: np.ndarray):
        self._feed(mic, ref)
        self.hint.update(self)

    def next_word(self) -> int | None:
        """The word you owe us when nothing is playing, if we know it."""
        if self.mode == "trade":
            return self.expect if self.handed else None
        return None if self.at_word is None else self.at_word + 1

    def _feed(self, mic: np.ndarray, ref: np.ndarray):
        self.t += 1
        if self.spot is not None and not self.eng.cueing:
            self._start_spot()
        if self.ears.aec:
            live = self.mode == "acappella" and self.harm.gain > 0.02
            self.ears.aec.trust = (0.5 if self.eng.playing else 0.0) if live else 1.0
        x = self.ears(mic, ref)
        residual = self.ears.residual
        if self.mode == "acappella" and self.ears.aec:
            # Live harmonies could chase their own echo, so a voice has to stand clear of what we play.
            a = self.ears.aec
            # (The balance keeps the recorded singers ~3 dB under you, so this leaves you room.)
            residual = max(residual, (0.15 if self.eng.playing else 0.08) * a.gain * a.ref_peak)
            if self.eng.cueing:
                self.hush = self.t + 30
        elif self.mode == "karaoke" and self.ears.aec and self.eng.playing and self.coach.gain > 0.2:
            # Same with the guide voice up: its leftovers are lyrics too, and must not pass for you.
            residual = max(residual, 0.12 * self.ears.aec.gain * self.ears.aec.ref_peak)
        was = self.vad.speech
        loud = self.vad.feed(x, residual)
        self.louds.append(bool(loud))
        if self.vad.speech and not was:
            self.turn_in_song = self.eng.playing
            self.flushed = False
            if self.eng.playing and self.mode != "trade" and self.ears.aec:
                # Until now it may have been hearing scraps of the record. Those words aren't yours.
                self.heard, self.saw = [], []
                for r in (self.rec, self.witness):
                    r.reset()
                    r.feed(np.concatenate(self.lately))
        if loud:
            self.last_voice = self.t
            self.flushed = False
            self._balance(float(np.mean(x ** 2)))
        if (self.eng.playing or self.alone) and self.mode != "trade":
            self.focus.feed(self.t, x, bool(loud and self.vad.speech))
        if self.mode == "acappella":
            self._harmonise()
        self.lately.append(x)
        done = self.rec.feed(x)
        if done:
            self.heard += done
        done = self.witness.feed(x)
        if done:
            self.saw += done
        words = self.heard + self.rec.partial

        if self._command(words):
            return
        playing = self.eng.playing
        if self.was_playing and not playing:
            self._song_paused()
        self.was_playing = playing

        if self.stopped:
            if self.vad.quiet > HOLD_LOST:
                self.stopped = False
                self._forget()
        elif self.mode == "trade":
            if not playing:
                self._listen()
            elif self.vad.speech and self.vad.quiet > HOLD_LOST:
                self._forget()
        else:
            if playing:
                self._follow(x)
                if not self.paused and self.eng.stop_at is None and self.focus.talking():
                    self._pause()
                    return
            elif self.paused:
                self._come_back()
            elif self.alone:
                self._on_your_own()
            else:
                self._join(words)
            if self.vad.speech and self.vad.quiet > HOLD_LOST:
                self._forget()
        if not self.vad.speech and self.rec.n > 16000 * 2 and not self.rec.partial:
            self.rec.reset()  # don't drag silence around
            self.witness.reset()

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
            self.saw += self.witness.flush()
            if self._command(self.heard, final=True):
                return
            a, b = (self.matcher.find(w, self.expect) for w in (self.heard, self.saw))
            self.match = b if b and (a is None or b.score > a.score) else a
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
            self.log.append((self.t, "placed", (max(0, m.end - m.n + 1), m.end)))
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
        if self.style == "noband" or (self.style == "auto" and not self.last_acappella
                                         and self.rng.random() < 0.4):
            band = 0.0
        self.last_acappella = band == 0.0
        self.eng.play(start, 1.0, band, *self._break_after(stop_i))
        self.sang, self.expect = (i, stop_i), stop_i + 1
        self.log.append((self.t, "answer", (i, stop_i, wait)))
        tag = "a cappella" if band == 0 else "full band"
        self.say(f"  ♪ {tag}")
        if i == song.first[line]:
            self.hint.sang_line()          # you got to the end of yours
        else:
            self.hint.helped = False
        self._forget()

    def _break_after(self, i: int) -> tuple[float, float]:
        """(stop time, fade) just after word i, never touching the next word."""
        e = self.song.words[i].e
        nxt = self.song.words[i + 1].s if i + 1 < len(self.song.words) else e + 2
        stop = max(e, min(e + 0.18, nxt - 0.02))
        return stop, max(0.04, min(0.18, stop - e + 0.04))

    def _forget(self):
        self.heard, self.saw, self.match, self.flushed = [], [], None, False
        self.vad.speech, self.turn_in_song = False, False
        self.rec.reset()
        self.witness.reset()

    def _song_paused(self):
        if self.pending == "trade":
            self.pending = None
            self.mode = "trade"
        self.log.append((self.t, "listening", self.expect))
        self.you.clear()
        if self.eng.pos >= self.eng.n / SR - 0.1:
            self.expect = 0
            if self.mode == "karaoke" and self.coach.lane == "solo" and self.soloed and not self.alone:
                self._new_spot()           # the end: another go, unless nobody is singing
        if self.paused:
            self.expect = self.paused["word"]
        self.turn_at = self.t
        if self.mode == "trade":
            self.handed = True
            self.say("  your line...")

    # ------------------------------------------------------------ singing together
    def _harmonise(self):
        """Your voice in, the group out. Runs every block, before anything that has to think."""
        v, song = self.vad, self.song
        active = v.speech and v.quiet < 8 and self.t > self.hush and not self.paused
        where = None
        if self.eng.playing:
            where = self.eng.pos
        elif self.place and self.t - self.last_voice < 400:
            where = self.place[1] + (self.t - self.place[0]) / 100
        echo = self.ears.aec.gain if self.ears.aec else 0.0
        self.harm.max_gain = min(8.0, 1.5 / np.sqrt(echo)) if echo > 1e-5 else 8.0   # can't howl
        out = self.harm(self.ears.clean, active, where)
        # Sit the group at the recorded singers' level, which is already balanced against you.
        level = float(np.clip(self.eng._lv[0] * np.sqrt(self.eng.vocal_pow) / 0.1, 0.3, 2.0))
        self.eng.choir.append(out * level)

        if self.eng.playing and self.eng.stop_at is None:
            # How much of the recent lyric did you actually sing? Judged only where there are words, so an
            # instrumental gap is fine, and over a few seconds, so one cough or blip changes nothing.
            w = song.words[song.word_at(self.eng.pos)]
            if w.s <= self.eng.pos <= w.e + 0.1:
                self.taking_part += 0.004 * (active - self.taking_part)
            if self.taking_part < 0.15:       # a couple of lines without you: they stop too
                self.eng.halt(0.8)
                self.say("  (waiting for you - just start singing)")

    def _set_mix(self, mix: str):
        self.mix = mix
        gains = MIXES[mix]
        self.say(f"  ◉ {MIX_NAMES[mix]}, {self.harm.n} harmony singer{'s' * (self.harm.n != 1)}")
        if self.eng.playing:
            if mix == "solo":
                self.place = (self.t, self.eng.pos)
                self.eng.halt(0.8)
            else:
                self.eng.set_stop(None)
                self.eng.fade_to(*gains[:2], 0.8, gains[2])    # a DJ's slow fader, not a switch
        elif mix != "solo" and self.place and self.t - self.last_voice < 150:
            self._start_together(self.place[1] + (self.t - self.place[0]) / 100 + self.io_delay)

    def _join(self, words: list[str]):
        """Nothing playing yet: as soon as we know where you are, come in beside you."""
        solo = self.mode == "acappella" and self.mix == "solo"
        known = solo and self.at_word is not None    # carrying on: a word or two is enough to follow you
        if words == self.joined or len(words) < (1 if known else 3):
            return
        if known:
            self.expect = max(0, self.at_word + 2 - len(words))
        self.joined = list(words)
        m = self.matcher.find(words, self.expect)
        if m and (m.n >= 3 or (known and 0 <= m.end - self.at_word <= 4)):
            at = self.song.words[m.end].e + PARTIAL_LAG
            self.place = (self.t, at)
            self.log.append((self.t, "placed", (max(0, m.end - m.n + 1), m.end)))
            if solo and m.end != self.at_word:
                w = self.song.words
                if self._ends_line(m.end) and (self.at_word is None or w[self.at_word].line <= w[m.end].line):
                    self.hint.sang_line()
                self.at_word = m.end
            if self.mode != "acappella" or self.mix != "solo":
                self._start_together(at + self.io_delay)

    # ------------------------------------------------------------ you stopped to talk
    def _song_time(self, t: int) -> float:
        """Where the song was, to your ears, at block t."""
        at = self.eng.pos_at((t * BLOCK / SR - self.io_delay) * SR)
        return self.eng.pos if at is None else at

    def _pause(self):
        """You're talking, not singing: stop, and remember the place you stopped singing."""
        f, w = self.focus, self.song.words
        end, began = f.stopped_at(), f.began()
        alone = self.alone
        sang_to = f.hit[1]
        if alone:
            i, help_ = alone["word"] + 1, None
            self._solo_over()
        elif (began - end) < 400:
            i = max(sang_to, min(sang_to + 4, self.song.word_at(self._song_time(end) - 0.1))) + 1
            help_ = self.before
        else:
            # You had been letting the song play: pick up from where the talking began.
            i, help_ = self.song.word_at(self._song_time(began)), None
        i = min(i, len(w) - 1)
        self.paused = dict(word=i, help=help_ or self.coach.state(), alone=bool(alone))
        self.eng.halt(0.5)
        self._forget()
        self.log.append((self.t, "paused", dict(word=i, song=w[i].s, talking=round((self.t - began) / 100, 2))))
        self.say("  (paused - sing on from where you were, or say \"keep going\")")

    def _come_back(self):
        """Paused: three of the song's words in a row-ish, around the place you left, and we're off again.
        Anywhere else in the song takes four, because a conversation goes on for a long time."""
        stop, w = self.paused["word"], self.song.words
        near = range(max(0, self.song.first[w[max(0, stop - 1)].line]), min(len(w), stop + 9))
        for words in (self.saw + self.witness.partial, self.heard + self.rec.partial):
            tail = words[-5:][::-1]
            for j in sorted(range(len(w)), key=lambda j: (j not in near, abs(j - stop))):
                if not tail or similar(tail[0], self.keys[j]) < 1:
                    continue
                span = 4 if j in near else 5
                hit = sum(similar(a, self.keys[j - k]) == 1 for k, a in enumerate(tail[:span]) if j >= k)
                if hit >= span - 1:
                    self.log.append((self.t, "placed", (max(0, j - hit + 1), j)))
                    if self.paused["alone"]:
                        self.log.append((self.t, "resumed", dict(word=j, song=w[j].e)))
                        self.paused = None
                        self._go_alone([j])
                    else:
                        self._resume(w[j].e + PARTIAL_LAG + self.io_delay, j)
                    return

    def _resume(self, at: float, word: int):
        was = self.paused
        self.log.append((self.t, "resumed", dict(word=word, song=round(at, 2))))
        self._start_together(at, was["help"])

    def _start_together(self, at: float, help_: tuple | None = None):
        karaoke = self.mode == "karaoke"
        if karaoke and help_:
            self.coach.carry_on(at, help_)
        else:
            self.coach.restart(at)
        self.before = None
        self.paused = self.alone = None
        self.over = 0
        self.focus.reset()
        self.vox_on = not karaoke
        lead, band, back = (MIXES[self.mix] if self.mode == "acappella" else
                            (self.coach.gain, 1.0, self.coach.gain) if karaoke else (0.9, 1.0, 0.9))
        self.eng.play(at, lead, band, back=back)
        if self.mode == "acappella":
            self.eng.fade_to(lead, band, 0.4, back)   # ease in under you
        self.taking_part = 1.0
        self.was_playing = True
        self.last_voice = self.t
        self._restart_timer()
        self.you.clear()
        self.log.append((self.t, "together", at))

    # ------------------------------------------------------------ the solo lane
    def _new_spot(self):
        """Somewhere in the chorus, as soon as nothing else is sounding."""
        if self.alone:
            self._solo_over()
        self.paused = None
        self.spot = pick(self.song, self.spots, self.last_spot, self.rng)

    def _start_spot(self):
        line, self.spot = self.spot, None
        self.last_spot, self.soloed = line, False
        self._forget()
        self.log.append((self.t, "spot", line))
        self._start_together(self.song.onset(self.song.first[line]))

    def _coming_in(self):
        """The record is playing. Is that you?"""
        v, pos = self.vad, self.eng.pos
        if v.speech and v.quiet < 10:
            self.over += 1
        elif v.quiet > 30:
            self.over = 0
        self.coach.dip = DIP if OVER < self.over < DOUBT else 1.0
        # On headphones the mic only ever hears you, so two words will do. On speakers, be surer.
        a = self.ears.aec
        need = 2 if a is None or (a.seen > 150 and a.gain < 1e-4) else 3
        got = self.coach.knows(pos, need) if v.speech and v.quiet < 30 else []
        if got:
            self.log.append((self.t, "takeover", got[-1]))
            self.eng.halt(0.35)
            self._go_alone(got)

    def _go_alone(self, got: list[int]):
        self.soloed, self.over = True, 0
        self.alone = dict(word=got[-1], at=self.song.words[got[-1]].e, since=self.t, voice=self.t, placed=self.t, first=got[0],
                          heard=set(got), words=None, flushed=False)
        self.expect = got[-1] + 1
        self.focus.sang(self.t - LATE, got[-1])

    def _on_your_own(self):
        """Nothing is playing. Keep your place from your words, and notice when you stop."""
        a, w = self.alone, self.song.words
        if self.focus.talking():
            self._pause()
            return
        # A lone loud block is a bump in the road. A voice fills most of a stretch.
        if sum(self.louds) >= 8:
            a["voice"] = self.t
        quiet = self.t - a["voice"]
        if quiet < 30:
            a["flushed"] = False
        elif not a["flushed"]:
            a["flushed"] = True                         # a breath, or the end: commit to all it heard
            self.heard += self.rec.flush()
            self.saw += self.witness.flush()
        words = (self.saw + self.witness.partial, self.heard + self.rec.partial)
        if words != a["words"]:
            a["words"] = words
            found = []
            for said in words:
                n = min(9, sum(x != "[unk]" for x in said))
                m = self.matcher.find(said, a["word"] + 2 - n) if n else None
                ahead = m.end - a["word"] if m else 0
                if 0 < ahead <= 2 or (0 < ahead <= 8 and m.n >= 3):
                    found.append(m)
            if found:
                m = max(found, key=lambda m: m.score)
                a["heard"].update(range(max(a["first"], m.end - m.n + 1), m.end + 1))
                a.update(word=m.end, placed=self.t, at=w[m.end].e + PARTIAL_LAG)
                self.expect = m.end + 1
                self.focus.sang(self.t - LATE, m.end)
                self.log.append((self.t, "placed", (max(0, m.end - m.n + 1), m.end)))
        if quiet < 60:
            return
        # You've stopped. What comes next, and is it late yet?
        n, here = a["word"] + 1, w[a["word"]].e
        if a["placed"] < a["voice"] - 60:
            # You sang on after the last word it caught: go by the clock, but not far.
            here = max(here, a["at"] + (a["voice"] - a["placed"]) / 100)
            while n < len(w) and n < a["word"] + 10 and w[n].s < here - 0.1:
                n += 1
        if n >= len(w):
            if quiet > OVERDUE * 100:
                self._new_spot()
            return
        gap = max(0.0, w[n].s - here)
        if gap > INTERLUDE:
            if quiet >= OVERDUE * 100:
                self._take_back(min(here + quiet / 100, w[n].s - 0.5), n)
        elif quiet >= (gap + OVERDUE) * 100:
            self._take_back(self.song.onset(n), n)

    def _take_back(self, at: float, n: int):
        self._solo_over()
        self.log.append((self.t, "handback", n))
        self._forget()
        self._start_together(at)
        self.focus.hit, self.focus.hits = (self.t, n - 1), 3      # you have been singing: talking still pauses it

    def _solo_over(self):
        a, self.alone = self.alone, None
        end = a["voice"]
        self.log.append((self.t, "solo", dict(first=a["first"], last=a["word"], heard=len(a["heard"]),
                                              seconds=round(max(0, end - a["since"]) / 100, 1))))

    def _restart_timer(self):
        # Vosk's word times count all audio it was ever fed, straight through resets.
        self.timer.reset()
        self.timer_t0, self.timer_fed0, self.timed_done = self.t, self.timer_fed, 0

    def _follow(self, x: np.ndarray):
        pos = self.eng.pos
        cur = self.song.word_at(pos)
        line = self.song.words[cur].line
        self.expect = cur

        done = self.timer.feed(x)
        self.timer_fed += 1
        words = done if done is not None else self.timer.partial[:-1]  # the newest may still change
        if len(words) > self.timed_done:
            self._measure(words, self.timed_done)
            self.timed_done = len(words)
        if done is not None or self.t - self.timer_t0 > 3000:
            self._restart_timer()
        self._steer()

        if self.vad.speech and self.vad.quiet < 10:
            for j in self.coach.listen(self.saw + self.witness.partial, pos):
                self._sang(j, self.t - LATE)
        if self.mode == "karaoke":
            if self.coach.lane == "solo" and not self.alone and self.eng.stop_at is None:
                self._coming_in()
            if not self.alone:
                self.coach.update(self)

    def _sang(self, j: int, t: int):
        """Word j of the song, sung in its place, at about block t."""
        self.log.append((self.t, "heard", j))
        self.focus.sang(min(t, self.t), j)
        self.before = self.coach.state()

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
                    best = (rank, err, j)
            if best and abs(best[1]) < 1.5:
                self.you.append((when, at + best[1] - when))
                if self.vad.speech and self.coach.hear(best[2], self.eng.pos):
                    self._sang(best[2], int((when + self.song.words[best[2]].e - self.song.words[best[2]].s) * 100))
                self.log.append((self.t, "err", best[1]))
                self.log.append((self.t, "word", dict(word=best[2], t=round(when - BLOCK / SR, 2), late=round(-best[1], 3))))

    def _steer(self):
        """Nudge speed so the song lands where you are. The band moves less in karaoke.

        Your words give a line: where you are in the song, and how fast you're going. Comparing that
        with playback NOW (not when the word was heard) is what stops it overshooting."""
        if self.t % 10:
            return
        span = 0.06 if self.mode == "karaoke" else 0.18
        if self.mode == "karaoke" and self.coach.lane == "solo":
            span = 0.0
        elif self.mode == "karaoke" and self.coach.lane == "jump":
            span = 0.18 if self.coach.holder == "you" else 0.0    # your part, your tempo; its part, the record's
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
    def _is_lyric(self, words: list[str], phrase: str) -> bool:
        """Did the words we took for a command fit the song instead, as consecutive lyric words?"""
        saw = [w for w in self.saw + self.witness.partial]
        before = len(" ".join(words).rsplit(phrase, 1)[0].split())
        if not before:
            m = self.matcher.find(saw, self.expect)
            return bool(m and m.n >= 2)
        # Sung words, then 'the command': only if the lyric really carries on through it.
        run = saw[-3:]
        return (len(saw) > before and len(run) >= 2
                and any(self.keys[i:i + len(run)] == run for i in range(len(self.keys) - len(run) + 1)))

    def _command(self, words: list[str], final=False) -> bool:
        if self.t < self.cmd_until or len(words) < 2:
            return False
        if self.eng.playing and self.ears.aec and self.ears.aec.seen < 150:
            return False      # can't yet tell your voice from our own coming back off the walls
        tail = " " + " ".join(words[-6:]) + " "
        for phrase in sorted(self.commands, key=len, reverse=True):
            if f" {phrase} " in tail:
                # The recogniser changes its mind mid-word, above all in noise: act once it has settled.
                if phrase != self.maybe[0]:
                    self.maybe = (phrase, self.t)
                # Straight after other words, with no pause, it is more likely singing: wait for the evidence.
                mid_flow = bool(" ".join(words).rsplit(phrase, 1)[0].strip())
                if self.t - self.maybe[1] < (50 if mid_flow else 15) and not final:
                    return False
                if self._is_lyric(words, phrase):
                    return False
                self.maybe = ("", 0)
                self.do(self.commands[phrase])
                return True
        self.maybe = ("", 0)
        return False

    def do(self, cmd: str):
        eng, song = self.eng, self.song
        self.log.append((self.t, "command", cmd))
        self.say(f"  » {cmd.replace('_', ' ')}")
        self.cmd_until = self.t + 60
        self._forget()
        self.spot, self.stopped = None, cmd == "stop"
        if cmd == "resume":
            if self.paused:
                i = self.paused["word"]
                self._resume(max(0.0, song.words[i].s - 2.5), i)       # a short run-up to the very word
            return
        if cmd in ("stop", "top", "trade", "now_you", "your_turn"):
            self.paused = None
        if cmd == "spot" or (cmd == "karaoke" and self.coach.lane == "solo"):
            self.mode, self.pending, self.vox_on = "karaoke", None, False
            if self.coach.lane != "solo":
                self.coach.set_lane("solo")
                self.log.append((self.t, "lane", "solo"))
            self._new_spot()
            return
        if self.alone and cmd != "now_you" and cmd != "lane_solo":
            n = min(self.alone["word"] + 1, len(song.words) - 1)
            self._solo_over()
            if cmd == "next_lane" or cmd.startswith("lane_"):
                self._start_together(song.onset(n))     # the other lanes need the band
        if cmd == "now_you":
            if self.mode == "karaoke":
                self.coach.know, self.coach.holder = 1.0, "you"   # it fades itself out
            elif self.mode == "acappella":
                self._set_mix("solo")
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
                if cmd == "karaoke":
                    self.coach.restart(eng.pos)
                eng.fade_to(0.9 if self.vox_on else self.coach.gain, 1.0, 0.25)
                self._restart_timer()
            else:
                i = self.expect if self.expect < len(song.words) else 0
                first = song.words[song.first[song.words[i].line]].s
                # A run-up so you can come in together: none of the previous line's words.
                self._start_together(max(0.0, first - (3.0 if cmd == "karaoke" else 1.5)))
                self.vox_on = cmd == "duet"
        elif cmd == "acappella" or cmd in MIXES or cmd == "next_mix" or cmd.startswith("singers_"):
            if cmd.startswith("singers_"):
                self.harm.n = int(cmd[-1])
            mixes = [m for m in MIXES if m != "backing" or song.backing is not None]
            if cmd == "backing" and cmd not in mixes:
                self.say("  (backing singers aren't split out for this song yet: run prepare again)")
                cmd = "everyone"
            if cmd == "next_mix" and self.mode == "acappella":
                cmd = mixes[(mixes.index(self.mix) + 1) % len(mixes)]
            self.mode, self.pending = "acappella", None
            self._set_mix(cmd if cmd in MIXES else self.mix)
        elif cmd == "next_lane" or cmd.startswith("lane_"):
            if cmd == "next_lane":
                step = 1 if self.mode == "karaoke" else 0
                lane = LANES[(LANES.index(self.coach.lane) + step) % len(LANES)]
            else:
                lane = cmd[5:]
            self.coach.set_lane(lane)
            self.log.append((self.t, "lane", lane))
            self.say(f"  ◉ karaoke: {NAMES[lane]}")
            if self.mode != "karaoke" or lane == "solo":
                self.do("karaoke")
        elif cmd in ("noband", "full", "auto"):
            self.style = cmd
            if eng.playing and self.mode in ("trade", "duet"):
                eng.fade_to(1.0, 0.0 if cmd == "noband" else 1.0, 0.15)
        elif cmd == "top":
            self.expect, self.place, self.at_word = 0, None, None
            if self.mode == "trade" or (self.mode == "acappella" and self.mix == "solo"):
                eng.halt(0.1)
            else:
                self._start_together(max(0.0, song.words[0].s - 3.0))
        elif cmd == "stop":
            eng.halt(0.25)
            self.pending = None
            self.mode = "acappella" if self.mode == "acappella" else "trade"
