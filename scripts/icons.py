"""Add any missing icons to icons/ from Leanny's images: weapon and kit art, sub/special icons, class icons.
usage: python scripts/icons.py [path/to/Leanny/splat3]"""
import json, sys, pathlib
from PIL import Image

root = pathlib.Path(__file__).resolve().parent.parent
img = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'splat3') / 'images'
out = root / 'icons'
out.mkdir(exist_ok=True)

def save(png, name, size):
    if (out / f'{name}.webp').exists():
        return
    if not png.exists():
        print('missing icon', png.name); return
    im = Image.open(png).convert('RGBA'); im.thumbnail((size, size), Image.LANCZOS)
    im.save(out / f'{name}.webp', 'WEBP', quality=85, method=6)

for w in json.loads((root / 'data/weapons.json').read_text())['weapons']:
    save(img / f"weapon_flat/Path_Wst_{w['row']}.png", w['row'], 96)
    for k in w['kits']:
        save(img / f"weapon_flat/Path_Wst_{k['row']}.png", f"kit_{k['row']}", 64)
        save(img / f"subspe/Wsb_{k['sub']}00.png", f"sub_{k['sub']}", 40)
        save(img / f"subspe/Wsp_{k['sp']}00.png", f"sp_{k['sp']}", 40)

TYPES = ['Shooters', 'Splatlings', 'Dualies', 'Blasters', 'Chargers', 'Rollers',
         'Brushes', 'Sloshers', 'Brellas', 'Stringers', 'Splatanas']   # IconTypeWpn_00 .. _10
for n, cls in enumerate(TYPES):
    save(img / f'weapon_type/IconTypeWpn_{n:02d}.png', f'class_{cls.lower()}', 48)
print(len(list(out.glob('*.webp'))), 'icons')
