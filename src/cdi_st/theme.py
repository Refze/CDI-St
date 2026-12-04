import re

_light = False

_D2L = {
    '#0d1117': '#f3ede1', '#0f141b': '#f6f1e7', '#161b22': '#ebe3d3', '#21262d': '#e2d8c5',
    '#30363d': '#cbbfa7', '#010409': '#fffcf5', '#000005': '#fffdf8', '#0a0d12': '#f1eadc',
    '#0d0e12': '#f4eee2', '#080a0e': '#efe7d8',
    '#e6edf3': '#2a251e', '#c0c4cc': '#3b342b', '#8b949e': '#5c5446', '#6e7681': '#6b6152',
    '#4f98a3': '#24666f', '#3fb950': '#1a6b2e', '#f85149': '#b4261d', '#f0883e': '#a8480a',
    '#bf8700': '#8a5b00', '#da3633': '#bb2d29', '#1f6feb': '#1a5fcf',
}
_L2D = {v: k for k, v in _D2L.items()}
# grey buttons carry white text, so their light face must stay mid-dark
_BTN = re.compile(r'(background(?:-color)?\s*:\s*)#30363d', re.I)
_L2D['#7d725f'] = '#30363d'
# figure frames need more contrast than widget borders
_MPL = dict(_D2L, **{'#30363d': '#8a8070'})
_MPL_INV = {v: k for k, v in _MPL.items()}
_RGBA = [(re.compile(r'rgba\(\s*255\s*,\s*255\s*,\s*255\s*,'), 'rgba(0,0,0,'),
         (re.compile(r'rgba\(\s*13\s*,\s*14\s*,\s*18\s*,'), 'rgba(250,246,238,'),
         (re.compile(r'rgba\(\s*15\s*,\s*15\s*,\s*20\s*,'), 'rgba(250,246,238,')]
_HEX = re.compile(r'#[0-9a-fA-F]{6}(?![0-9a-fA-F])')

LIGHT_QSS = ("QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox{background:#fffdf8}"
             "QPushButton:disabled{background:#8a8070;color:rgba(255,255,255,.6)}"
             "QProgressBar::chunk{background:#8cc3ca}"
             "QAbstractSpinBox::up-button,QAbstractSpinBox::down-button{background:#efe7d8;border:none;width:16px}"
             "QAbstractSpinBox::up-button{border-top-right-radius:4px}"
             "QAbstractSpinBox::down-button{border-bottom-right-radius:4px}"
             "QAbstractSpinBox::up-button:hover,QAbstractSpinBox::down-button:hover{background:#e2d8c5}"
             "QComboBox QAbstractItemView,QTableWidget,QLineEdit,QSpinBox,QDoubleSpinBox,QPlainTextEdit"
             "{selection-color:#ffffff}"
             "QToolTip{background:#fffaf0;color:#2a251e;border:1px solid #cbbfa7}")

_DARK_PAL = [('Window', '#0d1117'), ('WindowText', '#e6edf3'), ('Base', '#0d1117'),
             ('AlternateBase', '#161b22'), ('Text', '#e6edf3'), ('Button', '#21262d'),
             ('ButtonText', '#e6edf3'), ('Highlight', '#1f6feb'), ('HighlightedText', '#ffffff')]
_LIGHT_PAL = [('Window', '#f3ede1'), ('WindowText', '#2a251e'), ('Base', '#fffdf8'),
              ('AlternateBase', '#ebe3d3'), ('Text', '#2a251e'), ('Button', '#e2d8c5'),
              ('ButtonText', '#2a251e'), ('Highlight', '#1a5fcf'), ('HighlightedText', '#ffffff'),
              ('ToolTipBase', '#fffaf0'), ('ToolTipText', '#2a251e'), ('PlaceholderText', '#8a8070'),
              ('Light', '#ffffff'), ('Midlight', '#f1eadc'), ('Mid', '#cbbfa7'), ('Dark', '#a99d86'),
              ('Shadow', '#7d725f'), ('BrightText', '#ffffff'), ('Link', '#1a5fcf')]


def is_light():
    return _light


def set_light(on):
    global _light
    _light = bool(on)


def pick(dark, light):
    return light if _light else dark


def _sub(s, m):
    return _HEX.sub(lambda g: m.get(g.group(0).lower(), g.group(0)), s)


def c(col):
    if not _light or not isinstance(col, str):
        return col
    col = _sub(col, _D2L)
    for rx, rep in _RGBA:
        col = rx.sub(rep, col)
    return col


def qss(s):
    if not _light or not isinstance(s, str) or '#' not in s:
        return s
    return _sub(_BTN.sub(r'\g<1>#7d725f', s), _D2L)


def to_dark(s):
    if not isinstance(s, str) or '#' not in s:
        return s
    return _sub(s, _L2D)



def plotly_template():
    return pick('plotly_dark', 'plotly_white')


def _rgba(col, m):
    import matplotlib.colors as mc
    try:
        r = mc.to_rgba(col)
    except Exception:
        return None
    if r[3] == 0:
        return None
    v = m.get('#%02x%02x%02x' % tuple(int(round(x * 255)) for x in r[:3]))
    return None if v is None else mc.to_rgba(v, r[3])


def _patch(p, m):
    for get, put in ((p.get_facecolor, p.set_facecolor), (p.get_edgecolor, p.set_edgecolor)):
        v = _rgba(get(), m)
        if v is not None:
            put(v)


def _colls(cl, m):
    if cl.get_array() is not None:
        return
    for get, put in ((cl.get_facecolor, cl.set_facecolor), (cl.get_edgecolor, cl.set_edgecolor)):
        cols = get()
        if len(cols) == 0 or len(cols) > 64:
            continue
        new = [_rgba(tuple(x), m) for x in cols]
        if any(v is not None for v in new):
            put([v if v is not None else tuple(x) for v, x in zip(new, cols)])


def style_figure(fig):
    if _light:
        m = _MPL
        fig._cdi_lit = True
    elif getattr(fig, '_cdi_lit', False):
        m = _MPL_INV
    else:
        return
    from matplotlib.text import Text
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.collections import Collection
    arts = fig.findobj()
    for ax in fig.axes:
        for n in ('xaxis', 'yaxis', 'zaxis'):
            pane = getattr(getattr(ax, n, None), 'pane', None)
            if pane is not None:
                arts.append(pane)
    for a in arts:
        if isinstance(a, Text):
            v = _rgba(a.get_color(), m)
            if v is not None:
                a.set_color(v)
            bp = a.get_bbox_patch()
            if bp is not None:
                _patch(bp, m)
        elif isinstance(a, Patch):
            _patch(a, m)
        elif isinstance(a, Line2D):
            v = _rgba(a.get_color(), m)
            if v is not None:
                a.set_color(v)
            for raw, get, put in ((getattr(a, '_markeredgecolor', 'auto'), a.get_markeredgecolor, a.set_markeredgecolor),
                                  (getattr(a, '_markerfacecolor', 'auto'), a.get_markerfacecolor, a.set_markerfacecolor)):
                if isinstance(raw, str) and raw.lower() in ('auto', 'none'):
                    continue
                v = _rgba(get(), m)
                if v is not None:
                    put(v)
        elif isinstance(a, Collection):
            _colls(a, m)


def install(app):
    from PyQt6.QtWidgets import QWidget, QLabel
    from PyQt6.QtCore import QObject, QEvent
    global _ss, _txt, _base, _polish
    if getattr(QWidget, '_cdi_theme', False):
        return
    from PyQt6.QtGui import QPalette
    _base = QPalette(app.palette())
    _ss, _txt = QWidget.setStyleSheet, QLabel.setText

    def set_style(self, s):
        _ss(self, qss(s))

    def set_text(self, s):
        _txt(self, qss(s))

    QWidget.setStyleSheet, QLabel.setText = set_style, set_text
    QWidget._cdi_theme = True

    # text given to the QLabel constructor does not pass through setText
    class _Polish(QObject):
        def eventFilter(self, o, e):
            if _light and e.type() == QEvent.Type.Polish and isinstance(o, QLabel):
                t = o.text()
                if '#' in t:
                    n = qss(t)
                    if n != t:
                        _txt(o, n)
            return False

    _polish = _Polish(app)
    app.installEventFilter(_polish)

    import functools
    from matplotlib.figure import Figure
    draw = Figure.draw

    @functools.wraps(draw)
    def themed_draw(self, renderer):
        style_figure(self)
        return draw(self, renderer)

    Figure.draw = themed_draw


def _arrows():
    import os, tempfile
    from PyQt6.QtGui import QPixmap, QPainter, QPolygonF, QColor
    from PyQt6.QtCore import QPointF, Qt
    d = os.path.join(tempfile.gettempdir(), 'cdi_st_theme')
    os.makedirs(d, exist_ok=True)
    out = {}
    for name, pts in (('up', ((0, 5), (4.5, 0), (9, 5))), ('down', ((0, 0), (9, 0), (4.5, 5)))):
        for k, tag in ((1, ''), (2, '@2x')):
            pm = QPixmap(9 * k, 6 * k)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#5c5446'))
            p.drawPolygon(QPolygonF([QPointF(x * k, y * k) for x, y in pts]))
            p.end()
            pm.save(os.path.join(d, f'{name}{tag}.png'))
        out[name] = os.path.join(d, name + '.png').replace('\\', '/')
    return (f"QAbstractSpinBox::up-arrow{{image:url({out['up']});width:9px;height:6px}}"
            f"QAbstractSpinBox::down-arrow,QComboBox::down-arrow{{image:url({out['down']});width:9px;height:6px}}")


def apply(app, base_qss):
    from PyQt6.QtGui import QPalette, QColor
    pal = QPalette(_base)
    for role, col in (_LIGHT_PAL if _light else _DARK_PAL):
        pal.setColor(getattr(QPalette.ColorRole, role), QColor(col))
    if _light:
        for role in ('Text', 'WindowText', 'ButtonText'):
            pal.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), QColor('#9a8f7c'))
    app.setPalette(pal)
    extra = ''
    if _light:
        extra = LIGHT_QSS
        try:
            extra += _arrows()
        except Exception:
            pass
    app.setStyleSheet(qss(base_qss) + extra)


def switch(app, light, base_qss):
    from PyQt6.QtWidgets import QLabel
    set_light(light)
    apply(app, base_qss)
    conv = qss if light else to_dark
    canvases = []
    for w in app.allWidgets():
        s = w.styleSheet()
        if s:
            n = conv(s)
            if n != s:
                _ss(w, n)
        if isinstance(w, QLabel):
            t = w.text()
            if '#' in t:
                n = conv(t)
                if n != t:
                    _txt(w, n)
        if hasattr(w, 'draw_idle') and hasattr(w, 'figure'):
            canvases.append(w)
    for cv in canvases:
        try:
            cv.draw_idle()
        except Exception:
            pass
