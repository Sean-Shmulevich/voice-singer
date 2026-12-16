#!/bin/sh
# Fetch the small speech model (40 MB) and check it is the one this was tested with.
set -eu
cd "$(dirname "$0")/.."
name=vosk-model-small-en-us-0.15
[ -d "models/$name" ] && exit 0
mkdir -p models
tmp=$(mktemp -d)
curl -fsS -o "$tmp/m.zip" "https://alphacephei.com/vosk/models/$name.zip"
echo "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498  $tmp/m.zip" | shasum -a 256 -c -
unzip -q "$tmp/m.zip" -d models
rm "$tmp/m.zip" && rmdir "$tmp"
