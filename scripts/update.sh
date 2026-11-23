#!/bin/sh
# Rebuild index.html from the newest game version in Leanny/splat3.
set -e
cd "$(dirname "$0")/.."
[ -d splat3 ] || git clone --depth 1 --filter=blob:none --sparse https://github.com/Leanny/splat3 splat3
git -C splat3 pull --depth 1 -q
VER=$(python3 -c "import json;print(json.load(open('splat3/versions.json'))[-1])")
git -C splat3 sparse-checkout set --no-cone /versions.json /data/parameter/$VER/weapon/ /data/mush/$VER/WeaponInfoMain.json \
  /data/language/USen.json /images/weapon_flat/ /images/weapon_type/ /images/subspe/
python3 scripts/extract.py splat3/data
python3 scripts/icons.py splat3
python3 scripts/build.py
