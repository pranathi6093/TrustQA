"""Conversions into the TrustQA coordinate convention (schema.py docstring, D-02):
PDF points, top-left origin of the page AS DISPLAYED (after /Rotate), (x0,y0,x1,y1).

Verified behaviour (PyMuPDF 2.1, see PROJECT_STATE §7): ``page.get_text()`` and
``page.get_image_info()`` return UNROTATED coordinates even on rotated pages;
multiplying by ``page.rotation_matrix`` maps them onto the displayed page, and
``page.get_pixmap()`` renders the displayed page.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Optional

from trustqa.ingestion import warnings as W
from trustqa.ingestion.types import BBoxT
from trustqa.schemas.schema import ExtractionWarning

DEFAULT_TOLERANCE_PT = 1.0


def unrotated_to_displayed(bbox: BBoxT, rotation_matrix) -> BBoxT:  # rotation_matrix: pymupdf.Matrix
    import pymupdf

    r = pymupdf.Rect(bbox) * rotation_matrix
    r.normalize()
    return (r.x0, r.y0, r.x1, r.y1)


def bottomleft_to_topleft(left: float, top: float, right: float, bottom: float, page_height: float) -> BBoxT:
    """Bottom-left origin box (y grows upwards, so top > bottom) -> top-left origin."""
    y0 = page_height - max(top, bottom)
    y1 = page_height - min(top, bottom)
    return (min(left, right), y0, max(left, right), y1)


def pixels_to_points(bbox_px: BBoxT, dpi: float, offset: tuple[float, float] = (0.0, 0.0)) -> BBoxT:
    """Pixel box from a render at ``dpi`` of the displayed page (optionally of a crop
    whose top-left corner is at ``offset`` points) -> points."""
    s = 72.0 / dpi
    x0, y0, x1, y1 = bbox_px
    return (offset[0] + x0 * s, offset[1] + y0 * s, offset[0] + x1 * s, offset[1] + y1 * s)


def points_to_pixels(bbox_pt: BBoxT, dpi: float) -> tuple[int, int, int, int]:
    s = dpi / 72.0
    x0, y0, x1, y1 = bbox_pt
    return (int(round(x0 * s)), int(round(y0 * s)), int(round(x1 * s)), int(round(y1 * s)))


def normalize_bbox(
    bbox: Optional[BBoxT],
    width: float,
    height: float,
    tolerance: float = DEFAULT_TOLERANCE_PT,
    page_num: Optional[int] = None,
    component: Optional[str] = None,
) -> tuple[Optional[BBoxT], Optional[ExtractionWarning]]:
    """Clamp rounding overshoot within ``tolerance``; withhold (None + warning) boxes that are
    inverted or genuinely outside the page. A wrong box is worse than no box."""
    if bbox is None:
        return None, None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x0 > x1 or y0 > y1:
        return None, W.make_warning(
            W.BBOX_OUT_OF_PAGE, f"inverted bbox {list(bbox)} withheld", component=component, page_num=page_num
        )
    if x0 < -tolerance or y0 < -tolerance or x1 > width + tolerance or y1 > height + tolerance:
        return None, W.make_warning(
            W.BBOX_OUT_OF_PAGE,
            f"bbox {[round(v, 1) for v in bbox]} outside page {width:.1f}x{height:.1f} pt; withheld",
            component=component, page_num=page_num,
        )
    return (max(0.0, x0), max(0.0, y0), min(width, x1), min(height, y1)), None


def area(b: BBoxT) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: BBoxT, b: BBoxT) -> Optional[BBoxT]:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x0 >= x1 or y0 >= y1:
        return None
    return (x0, y0, x1, y1)


def overlap_fraction(inner: BBoxT, outer: BBoxT) -> float:
    """Fraction of ``inner``'s area lying inside ``outer``."""
    a = area(inner)
    if a <= 0:
        cx, cy = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2
        return 1.0 if outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3] else 0.0
    inter = intersection(inner, outer)
    return area(inter) / a if inter else 0.0


def union_bbox(boxes: Iterable[BBoxT]) -> Optional[BBoxT]:
    boxes = list(boxes)
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def union_area_ratio(boxes: Iterable[BBoxT], width: float, height: float, grid: int = 200) -> float:
    """Fraction of the page covered by the union of boxes (rasterised on a grid, so
    overlapping boxes are not double counted)."""
    boxes = [b for b in boxes if area(b) > 0]
    if not boxes or width <= 0 or height <= 0:
        return 0.0
    import numpy as np

    mask = np.zeros((grid, grid), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        c0, c1 = int(max(0, x0) / width * grid), int(np.ceil(min(width, x1) / width * grid))
        r0, r1 = int(max(0, y0) / height * grid), int(np.ceil(min(height, y1) / height * grid))
        mask[r0:r1, c0:c1] = True
    return float(mask.mean())


def rotate_unrotated_bbox(bbox: BBoxT, rotation: int, unrot_width: float, unrot_height: float) -> BBoxT:
    """Pure-Python equivalent of ``Rect * page.rotation_matrix`` for /Rotate in
    {0, 90, 180, 270} (top-left origin). Verified against PyMuPDF in tests."""
    x0, y0, x1, y1 = bbox
    W_, H_ = unrot_width, unrot_height
    rot = rotation % 360
    if rot == 0:
        return (x0, y0, x1, y1)
    if rot == 90:
        return (H_ - y1, x0, H_ - y0, x1)
    if rot == 180:
        return (W_ - x1, H_ - y1, W_ - x0, H_ - y0)
    if rot == 270:
        return (y0, W_ - x1, y1, W_ - x0)
    raise ValueError(f"unsupported rotation {rotation}")
