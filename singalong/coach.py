"""Karaoke help that comes and goes by degrees: how well do they know this bit, and who should carry it?

Lanes are different answers to the same question, kept side by side so they can be tried and compared:
  gentle  words always on screen; the guide voice fades as you show you know them, and returns if you slip
  letgo   the same, but once the guide has gone the words fade too
  jump    the guide sings the song; come in wherever you know it and it steps back; stop and it takes over
  solo    starts at a line of the chorus; come in and the record stops, so you are on your own; stop and it
          comes back (who plays when is decided in director.py)
  memory  band only and no words; a hint when you stall, and the guide if you are lost
"""
from __future__ import annotations

from collections import deque

from .match import UNK, similar

LANES = ("gentle", "letgo", "jump", "memory", "solo")
NAMES = {"gentle": "words stay, voice fades", "letgo": "voice fades, then the words", "jump": "jump in where you know it",
         "memory": "from memory", "solo": "jump in and you're on your own"}
FULL = 0.9            # guide voice at its loudest
KNOW, SHAKY = 0.75, 0.35   # at KNOW the guide is silent, at SHAKY it is all the way up
FALL, RISE = 6.0, 0.7      # seconds for the guide to go from full to nothing, and back
VERDICT = 1.8         # the recogniser can be this late; only then is a word called missed
LOST = 0.7            # silent for this long in total while there were words to sing (breaths between lines are free)
JUMP_WORDS = 3        # lyric words, close together, that mean "I've got this"
STEP = 0.1            # seconds between decisions


class Coach:
    def __init__(self, song, lane="gentle", guide=True):
        self.song, self.lane, self.guide = song, lane, guide
        self.keys = [w.key for w in song.words]
        self.dip = 1.0             # solo: everything drops to this while we make sure it's you
        self.restart(0.0)

    def restart(self, pos: float, keep=False):
        """The song starts or jumps. keep: carry on with what we already know about the singer."""
        self.next = self.song.word_at(pos) + (pos > self.song.words[0].s)   # first word still to be judged
        self.heard: set[int] = set()
        self.voiced: dict[int, list] = {}
        self.recent: deque = deque(maxlen=12)         # (song time, word) heard lately
        self.seen: list[str] = []
        self.quiet = 0.0                              # seconds of words gone by unsung
        self.slips = 0                                # words missed in a row
        self.dip = 1.0
        if not keep:
            self.know = 1.0 if self.lane == "memory" else 0.0
            self.holder = "guide" if self.lane == "jump" else "you"
            self.gain = 0.0 if self.lane == "memory" or not self.wants_guide else FULL
            self.words = 0.0 if self.lane == "memory" else 1.0
            self.lost = False

    def state(self) -> tuple:
        return self.know, self.holder, self.gain, self.words

    def carry_on(self, pos: float, state: tuple):
        """Back after an interruption: as well as they knew it before."""
        self.restart(pos, keep=True)
        self.know, self.holder, self.gain, self.words = state
        self.lost = False

    @property
    def wants_guide(self) -> bool:
        return self.guide or self.lane in ("jump", "solo")       # without a guide there is nobody to jump in on

    def set_lane(self, lane: str):
        was = self.gain
        self.lane = lane
        pos_next = self.next
        self.restart(0.0)
        self.next = pos_next
        self.gain = was                                # glide from wherever the voice is now

    # ---- evidence
    def hear(self, j: int, at: float):
        if j not in self.heard:
            self.heard.add(j)
            self.recent.append((at, j))
            return True
        return False

    def listen(self, words: list[str], pos: float) -> list[int]:
        """Quick evidence, straight from the lyric-only recogniser: which words of the song were just sung?
        Only words in the right place count, and only beside a neighbour, so chatter proves nothing."""
        if words == self.seen:
            return []
        self.seen = list(words)
        tail, here, new = words[-4:], self.song.word_at(pos), []
        for k in range(1, len(tail)):
            a, b = tail[k - 1], tail[k]
            if UNK in (a, b):
                continue
            for j in range(max(1, here - 6), min(len(self.keys), here + 4)):
                if similar(b, self.keys[j]) == 1.0 and similar(a, self.keys[j - 1]) == 1.0:
                    new += [i for i in (j - 1, j) if self.hear(i, pos)]
                    break
        return new

    # ---- decisions
    def update(self, d) -> None:
        """Every 10 ms while karaoke is playing."""
        pos, w = d.eng.pos, self.song.words
        now = self.song.word_at(pos)
        singing = d.vad.speech and d.vad.quiet < 10
        v = self.voiced.setdefault(now, [0, 0])
        v[0] += singing
        v[1] += 1
        inside = w[now].s <= pos <= w[now].e + 0.1
        if d.vad.speech and d.vad.quiet < 10:
            self.quiet = 0.0
        elif inside:
            self.quiet += 0.01
        if d.t % 10:
            return
        while self.next < len(w) and w[self.next].e + VERDICT < pos:
            self._judge(self.next)
            self.voiced.pop(self.next - 1, None)
            self.next += 1
        was_lost, self.lost = self.lost, self.quiet > LOST
        if self.lost and not was_lost:
            d.log.append((d.t, "lost", now))
        if self.lane == "jump":
            self._hand_over(d, pos, now)
        self._voice(d)
        self._words()

    def _judge(self, j: int):
        """One word is behind us: sung, sung but not recognised, or not sung?"""
        on, total = self.voiced.get(j, (0, 0))
        if j in self.heard:
            self.know += 0.10 * (1 - self.know)
            self.slips = 0
        elif total and on / total > 0.4:
            if len(self.keys[j]) > 2:         # tiny words are missed all the time; hold nothing against you
                self.slips += 1               # one slip is nothing; several running means trouble
                self.know += min(0.30, 0.05 * self.slips) * (0.2 - self.know)
        else:
            self.know += 0.2 * (0 - self.know)

    def knows(self, pos: float, need=JUMP_WORDS) -> list[int]:
        """Enough real lyric words within a stretch of five, sung on time: they know this bit."""
        got = {j for at, j in self.recent if pos - at < 3.0}
        return sorted(got) if any(sum(j in got for j in range(a, a + 5)) >= need for a in got) else []

    def _hand_over(self, d, pos, now):
        if self.holder == "guide":
            if self.knows(pos):
                self.holder, self.know = "you", 0.85
                d.log.append((d.t, "takeover", now))
        elif self.lost or self.know < 0.4:
            self.holder = "guide"
            self.recent.clear()
            d.you.clear()                     # back to the record's own tempo
            d.log.append((d.t, "handback", now))

    def _voice(self, d):
        x = min(1.0, max(0.0, (KNOW - self.know) / (KNOW - SHAKY)))
        want = FULL * x * x * (3 - 2 * x)
        if self.lost:
            want = max(want, 0.65)
        if self.lane == "jump":
            want = FULL if self.holder == "guide" else 0.0
        if self.lane == "solo":
            want = FULL
        if not self.wants_guide:
            want = 0.0
        fall = 1.4 if self.lane == "jump" else FALL     # a handover is quicker than a lesson, still a fade
        self.gain += min(STEP / RISE * FULL, max(-STEP / fall * FULL, want - self.gain))
        d.eng.fade_to(self.gain * self.dip, self.dip, STEP)

    def _words(self):
        want = 0.0 if self.lane == "memory" else 1.0
        if self.lane == "letgo" and self.gain < 0.05 and self.know > KNOW and not self.lost:
            want = 0.0
        self.words += min(STEP / 0.4, max(-STEP / 5.0, want - self.words))

    # ---- what the screen needs
    def lyrics(self, pos: float) -> dict | None:
        """The line being sung and the one after, from the song's own private word file."""
        if self.words < 0.02:
            return None
        s, w = self.song, self.song.words
        k = w[s.word_at(pos)].line
        if pos > w[s.last[k]].e + 0.25 and k + 1 < len(s.lines):
            k += 1                             # line done: bring the next one up, ready
        if w[s.first[k]].s - pos > 6:
            return None                        # a long instrumental break
        nxt = s.line_text(k + 1) if k + 1 < len(s.lines) else ""
        return dict(now=[w[i].text for i in s.lines[k]], next=nxt, at=sum(w[i].s <= pos + 0.05 for i in s.lines[k]) - 1,
                    line=k, show=round(self.words, 2))
