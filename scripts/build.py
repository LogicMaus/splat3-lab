"""Embed data/weapons.json and icons/*.webp into site/template.html -> index.html (one self-contained page)."""
import json, pathlib, base64
root = pathlib.Path(__file__).resolve().parent.parent
data = json.loads((root / 'data/weapons.json').read_text())
icons = {f.stem: 'data:image/webp;base64,' + base64.b64encode(f.read_bytes()).decode()
         for f in sorted((root / 'icons').glob('*.webp'))}
html = (root / 'site/template.html').read_text()
treat = (root / 'treat/treat-maus.js').read_text()   # separately licensed tip button, see treat/LICENSE
out = (html.replace('/*__DATA__*/null', json.dumps(data, separators=(',', ':')).replace('</', '<\\/'))
           .replace('/*__ICONS__*/{}', json.dumps(icons))
           .replace('/*__TREAT__*/', treat.replace('</', '<\\/')))
(root / 'index.html').write_text(out)
print(f"index.html written ({len(out) // 1024} KB, {len(data['weapons'])} weapons, v{data['meta']['version']})")
