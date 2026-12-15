"""Embed the report's plots and main TSV so a saved HTML opens offline."""
import base64
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import re
import sys
from urllib.parse import unquote

from PIL import Image

TASK = Path(__file__).resolve().parents[2]
DEPS = TASK / "work/deps"
FONTS = DEPS / "matplotlib/mpl-data/fonts/ttf"
LINKED_FIGURE = re.compile(
    r'<figure><a href="(?P<path>[^"]+\.svg)"><img src="(?P=path)"(?P<attributes>[^>]*)></a>'
)


def encode(svg):
    sys.path.append(str(DEPS))
    from resvg_py import svg_to_bytes

    font_files = [str(FONTS / f"DejaVuSans{suffix}.ttf")
                  for suffix in ("", "-Bold", "-Oblique", "-BoldOblique")]
    png = svg_to_bytes(svg_path=str(svg), width=2400, dpi=96, skip_system_fonts=True,
                       font_files=font_files)
    with Image.open(BytesIO(bytes(png))) as image, BytesIO() as buffer:
        image.save(buffer, "WEBP", lossless=True, method=4)
        return image.size, base64.b64encode(buffer.getvalue()).decode("ascii")


def embed_figures(html, directory):
    sources = dict.fromkeys(m["path"] for m in LINKED_FIGURE.finditer(html))
    for url in sources:
        sources[url] = (directory / unquote(url)).resolve()
    with ProcessPoolExecutor(max_workers=6) as executor:
        embedded = dict(zip(sources, executor.map(encode, sources.values())))

    def replace(match):
        (width, height), encoded = embedded[match["path"]]
        return (f'<figure><img src="data:image/webp;base64,{encoded}" '
                f'width="{width}" height="{height}"{match["attributes"]}>')

    html, count = LINKED_FIGURE.subn(replace, html)
    assert count == len(sources) and count > 0
    return html


def data_link(path):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<a download="{path.name}" href="data:text/tab-separated-values;charset=utf-8;base64,{data}">'
            '下载 512 配置 TSV</a>')
