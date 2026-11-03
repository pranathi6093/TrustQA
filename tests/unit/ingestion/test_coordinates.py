"""Coordinate convention (D-02): verified against PyMuPDF's own rotation matrix and rendering."""

from __future__ import annotations

import numpy as np
import pymupdf
import pytest

from trustqa.ingestion import coordinates as C


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_pure_rotation_matches_pymupdf_matrix(rotation):
    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=800)
    pg.set_rotation(rotation)
    box = (100.0, 78.5, 185.6, 106.0)
    expected = C.unrotated_to_displayed(box, pg.rotation_matrix)
    got = C.rotate_unrotated_bbox(box, rotation, 600, 800)
    assert got == pytest.approx(expected, abs=1e-3)  # PyMuPDF rects are float32


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_converted_word_box_encloses_rendered_ink(rotation):
    """Ground truth: the converted box must sit where the word is actually drawn."""
    doc = pymupdf.open()
    pg = doc.new_page(width=600, height=800)
    pg.insert_text((100, 100), "MARKER", fontsize=20)
    pg.set_rotation(rotation)
    word = next(w for w in pg.get_text("words") if w[4] == "MARKER")
    x0, y0, x1, y1 = C.unrotated_to_displayed(word[:4], pg.rotation_matrix)
    pix = pg.get_pixmap(dpi=72)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, 0]
    ys, xs = np.where(a < 128)
    assert (pix.width, pix.height) == (round(pg.rect.width), round(pg.rect.height))
    assert x0 - 1 <= xs.min() and xs.max() <= x1 + 1
    assert y0 - 1 <= ys.min() and ys.max() <= y1 + 1


def test_bottomleft_to_topleft():
    # bottom-left box from y=700 (top) down to y=680 on a 792pt page -> top-left y 92..112
    assert C.bottomleft_to_topleft(72, 700, 200, 680, 792) == (72, 92, 200, 112)


def test_pixels_to_points_with_offset():
    assert C.pixels_to_points((300, 600, 600, 900), dpi=300, offset=(10, 20)) == (82, 164, 154, 236)
    assert C.points_to_pixels((72, 72, 144, 144), 300) == (300, 300, 600, 600)


def test_normalize_bbox_clamps_rounding_and_withholds_bad_boxes():
    assert C.normalize_bbox((-0.4, 0, 612.6, 792), 612, 792)[0] == (0.0, 0.0, 612.0, 792.0)
    box, w = C.normalize_bbox((0, 0, 700, 100), 612, 792, page_num=3)
    assert box is None and w.code == "BBOX_OUT_OF_PAGE" and w.page_num == 3
    box, w = C.normalize_bbox((100, 50, 10, 60), 612, 792)
    assert box is None and w is not None
    assert C.normalize_bbox(None, 612, 792) == (None, None)


def test_union_area_ratio_no_double_counting():
    page = (0, 0, 100, 100)
    assert C.union_area_ratio([page, page], 100, 100) == pytest.approx(1.0)
    assert C.union_area_ratio([(0, 0, 50, 100), (25, 0, 75, 100)], 100, 100) == pytest.approx(0.75, abs=0.02)
    assert C.union_area_ratio([], 100, 100) == 0.0


def test_overlap_fraction():
    assert C.overlap_fraction((0, 0, 10, 10), (0, 0, 5, 10)) == pytest.approx(0.5)
    assert C.overlap_fraction((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
