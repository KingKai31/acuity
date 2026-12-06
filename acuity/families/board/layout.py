"""Grid layout and glyph tiles shared by the renderer, decoder and mutants."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from acuity.core.errors import AcuityError

FONT_PATH = Path(__file__).resolve().parents[3] / "assets" / "fonts" / "DejaVuSansMono.ttf"
CAP_PER_EM = 1493 / 2048
ADVANCE_PER_EM = 1233 / 2048
CELL_H_PER_EM = 1.5
SUPERSAMPLE = 4
ROWS = 6
GAP_CELLS = 2
# (name, width in cells, header text)
COLUMNS = (
    ("dest", 12, "DESTINATION"),
    ("time", 5, "TIME"),
    ("plat", 4, "PLAT"),
    ("status", 9, "STATUS"),
)
VALUE_WIDTH = {"dest": 12, "time": 5, "plat": 2, "status": 9}
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789: "


def cell_size(size_px: float) -> tuple[int, int]:
    """Cell (width, height) for a cap height; the em is a function of the height alone."""
    height = round(CELL_H_PER_EM * size_px / CAP_PER_EM)
    return width_for(height), height


def width_for(height: int) -> int:
    return round((ADVANCE_PER_EM + 0.04) * height / CELL_H_PER_EM)


@lru_cache(maxsize=4096)
def glyph_tile(char: str, width: int, height: int) -> npt.NDArray[np.float64]:
    """Ink coverage in [0, 1] of one character cell (read-only)."""
    if not FONT_PATH.is_file():
        raise AcuityError(f"bundled font missing: {FONT_PATH}")
    em = height / CELL_H_PER_EM * SUPERSAMPLE
    font = ImageFont.truetype(str(FONT_PATH), em, layout_engine=ImageFont.Layout.BASIC)
    canvas = PILImage.new("L", (width * SUPERSAMPLE, height * SUPERSAMPLE), 0)
    baseline = (height * SUPERSAMPLE + CAP_PER_EM * em) / 2
    ImageDraw.Draw(canvas).text(
        (width * SUPERSAMPLE / 2, baseline), char, fill=255, font=font, anchor="ms"
    )
    small = canvas.resize((width, height), PILImage.Resampling.BOX)
    tile = np.asarray(small, dtype=np.float64) / 255.0
    tile.setflags(write=False)
    return tile
