import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure

from cdi_st import theme


def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _ratio(a, b):
    la, lb = sorted((_lum(a), _lum(b)))
    return (lb + 0.05) / (la + 0.05)


def test_light_colours_are_readable_and_reversible():
    m = theme._D2L
    assert len(set(m.values())) == len(m)
    for text in ('#e6edf3', '#c0c4cc', '#8b949e', '#6e7681', '#4f98a3', '#3fb950', '#f85149',
                 '#f0883e', '#bf8700', '#da3633', '#1f6feb'):
        for bg in ('#0d1117', '#0f141b', '#000005', '#010409'):
            assert _ratio(m[text], m[bg]) >= 4.5, (text, bg)
    src = "QWidget{background:#0d1117;color:#E6EDF3;border:1px solid #30363d}QPushButton{background:#30363d}"
    theme.set_light(True)
    try:
        light = theme.qss(src)
        assert '#0d1117' not in light.lower() and '#e6edf3' not in light.lower()
        assert theme.to_dark(light).lower() == src.lower()
    finally:
        theme.set_light(False)
    assert theme.qss(src) == src


def test_exported_figure_follows_the_theme(tmp_path):
    rc = {'figure.facecolor': '#0d1117', 'axes.facecolor': '#000005', 'axes.edgecolor': '#30363d',
          'axes.labelcolor': '#e6edf3', 'text.color': '#e6edf3', 'xtick.color': '#8b949e', 'ytick.color': '#8b949e'}
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=(3, 2))
        ax = fig.add_subplot(111)
        ax.plot(np.arange(5), color='#3fb950')
        ax.set_title('t')
    for light, bg in ((True, (243, 237, 225)), (False, (13, 17, 23))):
        theme.set_light(light)
        theme.style_figure(fig)
        p = str(tmp_path / f'f{int(light)}.png')
        fig.savefig(p, facecolor=fig.get_facecolor())
        px = (matplotlib.image.imread(p)[1, 1, :3] * 255).round().astype(int)
        assert tuple(px) == bg
        dark_text = _lum(matplotlib.colors.to_hex(ax.title.get_color())) < 0.1
        assert dark_text == light
    theme.set_light(False)
