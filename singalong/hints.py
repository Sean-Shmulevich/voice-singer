"""The memory game. Nothing on screen while you're on it; stall and you get a nudge: the next word's first
letter, then, if you're still stuck, the word. Never a line, never ahead of time."""
from __future__ import annotations

LETTER, WORD = 1, 2
STUCK = 150       # blocks between the letter and the word (1.5 s)
LEFT = 1500       # nobody sings for this long: they've wandered off, go dark


class Prompter:
    def __init__(self, song, kind="both"):
        self.song, self.kind = song, kind      # "both", "letter" (never the whole word) or "off"
        self.level, self.word = 0, -1
        self.since = None                      # block when this stall began
        self.streak = self.best = 0            # lines in a row from memory
        self.line, self.voiced, self.blocks, self.helped = -1, 0, 0, False

    @property
    def text(self) -> str:
        if not self.level or not 0 <= self.word < len(self.song.words):
            return ""
        w = self.song.words[self.word]
        return next(c for c in w.key if c.isalpha()) if self.level == LETTER else w.text.strip(",.;:!?\"")

    def update(self, d):
        singing = d.vad.speech and d.vad.quiet < 8
        together = d.eng.playing and d.mode != "trade"
        if together:
            self._count_line(d, singing)
        word = None if singing else (self._together(d) if together else self._alone(d))
        showing = d.mode == "karaoke" and (d.eng.playing or d.alone) and d.coach.words > 0.2
        if word is None or self.kind == "off" or showing:
            self.level, self.since = 0, None
            return
        if self.since is None:
            self.since = d.t
        self.word = word
        self.level = WORD if d.t - self.since >= STUCK and self.kind == "both" else LETTER
        self.helped = True
        if self.level == WORD:
            self.streak = 0

    def _together(self, d):
        """The music is moving: you're stalled once a word you should have sung has gone by."""
        pos, words = d.eng.pos, self.song.words
        now = self.song.word_at(pos)
        silent = (d.t - d.last_voice) / 100
        missed = words[now].s if pos - words[now].s > 0.5 else (words[now - 1].s if now else 1e9)
        if not (pos - silent < missed <= pos - 0.5) or silent < 0.6:
            # Already helping? Stay until they're back in, unless there's nothing to sing.
            if self.since is None:
                return None
        # Aim a little ahead and hold it until it has passed: one word you can catch, not a ticker.
        if self.since is not None and -0.2 < words[self.word].s - pos < 2.5:
            return self.word
        nxt = next((i for i in range(now + 1, len(words)) if words[i].s >= pos + 0.6), None)
        if nxt is None or words[nxt].s - pos > 2.5:
            return None                         # an instrumental break is not a stall
        return nxt

    def _alone(self, d):
        """Your turn, no clock running: be patient, and a bit more so where the song itself pauses."""
        i = d.next_word()
        if i is None or not 0 <= i < len(self.song.words) or d.eng.playing:
            return None
        quiet = d.t - max(d.last_voice, d.turn_at)
        w = self.song.words
        rest = min(3.0, max(0.0, w[i].s - w[i - 1].e)) if i else 0.0
        if quiet < 110 + rest * 100 or quiet > LEFT:
            return None
        return i

    # ---- lines from memory
    def _count_line(self, d, singing):
        line = self.song.words[self.song.word_at(d.eng.pos)].line
        if line != self.line:
            if self.line >= 0 and self.blocks > 50:
                self.sang_line(self.voiced / self.blocks > 0.35)
            self.line, self.voiced, self.blocks, self.helped = line, 0, 0, False
        self.blocks += 1
        self.voiced += singing

    def sang_line(self, really=True):
        if really and not self.helped:
            self.streak += 1
            self.best = max(self.best, self.streak)
        self.helped = False
