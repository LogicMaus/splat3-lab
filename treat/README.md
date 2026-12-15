# Treat Maus

A tip button featuring LogicMaus. At rest, Maus peeks over the button. On hover, a rose hip pops in and Maus nibbles it.

```html
<script src="treat-maus.js"></script>
<treat-maus href="https://ko-fi.com/C6N62BKPOK"></treat-maus>
```

`treat-maus.js` is self-contained: no outside requests or tracking, and its styles can't clash with the host page. Optional `label` attribute changes the text (default "Treat Maus").

To change the art or style, edit `treat-maus.template.js` or the face images, then run `python3 make.py`.
