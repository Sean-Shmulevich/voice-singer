#!/bin/sh
# Double-click me. Gets everything ready the first time, then just sing.
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")" || exit 1
for need in uv ffmpeg; do
  command -v $need >/dev/null || { echo "Please install $need first:  brew install $need"; read -r _; exit 1; }
done
sh scripts/get-model.sh || exit 1
for f in songs/*.mp3 songs/*.m4a songs/*.wav songs/*.flac; do
  [ -f "$f" ] || continue
  [ -f "${f%.*}/song.json" ] && continue
  echo "Getting $f ready. This happens once and takes a few minutes..."
  uv run --group prepare python -m singalong.prepare "$f" || exit 1
done
set -- songs/*/song.json
if [ ! -f "$1" ]; then
  echo "Put your own copy of a song in:  $PWD/songs  then open me again."
  open songs; read -r _; exit 0
fi
pick=1
if [ $# -gt 1 ]; then
  i=0; for s in "$@"; do i=$((i+1)); echo "  $i  $(basename "$(dirname "$s")" | tr _ ' ')"; done
  printf "Which song? "; read -r pick
fi
case "$pick" in ''|*[!0-9]*) pick=1;; esac
[ "$pick" -ge 1 ] && [ "$pick" -le $# ] || pick=1
shift $((pick-1))
uv run python -m singalong "$(dirname "$1")" --mode acappella
echo "Bye! Press return to close."; read -r _
