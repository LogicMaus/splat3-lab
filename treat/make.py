"""Build treat-maus.js: put the two face images into the template so the button is one self-contained file."""
import base64, pathlib
here = pathlib.Path(__file__).resolve().parent
uri = lambda f: 'data:image/webp;base64,' + base64.b64encode((here / f).read_bytes()).decode()
js = (here / 'treat-maus.template.js').read_text()
js = js.replace('__HAPPY__', uri('maus-happy.webp')).replace('__CONTENT__', uri('maus-content.webp'))
(here / 'treat-maus.js').write_text(js)
print(f'treat-maus.js written ({len(js) // 1024} KB)')
