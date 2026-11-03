"""Generate test PDFs with PyMuPDF so fixtures are reproducible from code.

Every generator writes to ``path`` and returns it. "Scanned" pages are built by
rendering a text page to a bitmap and placing ONLY the bitmap on a new page
(no text layer), which is what a scanner produces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pymupdf

LETTER = (612, 792)
PARA1 = ("TrustQA verifies every answer against its sources. Research spending rose sharply "
         "in 2025 as the institute expanded its laboratory network across three regions.")
PARA2 = ("The audit committee reviewed the methodology and confirmed that the reported figures "
         "follow the same accounting definitions as the previous reporting period.")


def _text_page(doc, heading: str, paras: list[str], y0: float = 72) -> None:
    pg = doc.new_page(width=LETTER[0], height=LETTER[1])
    pg.insert_text((72, y0), heading, fontsize=20)
    rect = pymupdf.Rect(72, y0 + 20, 540, y0 + 400)
    pg.insert_textbox(rect, "\n\n".join(paras), fontsize=11)


def digital(path: Path) -> Path:
    doc = pymupdf.open()
    _text_page(doc, "Annual Report 2025", [PARA1, PARA2])
    pg = doc.new_page(width=LETTER[0], height=LETTER[1])
    pg.insert_text((72, 72), "Financial Performance", fontsize=16)
    pg.insert_textbox(pymupdf.Rect(72, 90, 540, 400), PARA2 + "\n\n" + PARA1, fontsize=11)
    doc.save(path)
    return path


def _bitmap_of(heading: str, paras: list[str], dpi: int = 200) -> pymupdf.Pixmap:
    tmp = pymupdf.open()
    _text_page(tmp, heading, paras)
    return tmp[0].get_pixmap(dpi=dpi)


def scanned(path: Path, invisible_text: Optional[str] = None, dpi: int = 200) -> Path:
    """Image-only page; optionally with an invisible (render mode 3) text layer."""
    doc = pymupdf.open()
    pg = doc.new_page(width=LETTER[0], height=LETTER[1])
    pg.insert_image(pg.rect, pixmap=_bitmap_of("Scanned Memorandum", [PARA1, PARA2], dpi))
    if invisible_text is not None:
        pg.insert_textbox(pymupdf.Rect(72, 92, 540, 500), invisible_text, fontsize=11, render_mode=3)
    doc.save(path)
    return path


def garbage_layer_scan(path: Path) -> Path:
    junk = " ".join(["@#$%", "^&*()", "~~||", "}{][", "<<>>", "%%$$", "!!@@"] * 12)
    return scanned(path, invisible_text=junk)


def embedded_ocr_scan(path: Path) -> Path:
    return scanned(path, invisible_text=PARA1 + " " + PARA2)


def mixed(path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=LETTER[0], height=LETTER[1])
    pg.insert_text((72, 72), "Mixed Content Page", fontsize=18)
    pg.insert_textbox(pymupdf.Rect(72, 90, 540, 250), PARA1, fontsize=11)
    tmp = pymupdf.open()
    t = tmp.new_page(width=468, height=200)
    t.insert_textbox(pymupdf.Rect(10, 10, 458, 190), "Scanned appendix: the field survey recorded "
                     "forty two stations in total.", fontsize=14)
    pg.insert_image(pymupdf.Rect(72, 400, 540, 600), pixmap=t.get_pixmap(dpi=250))
    doc.save(path)
    return path


def rotated(path: Path, rotation: int = 90) -> Path:
    doc = pymupdf.open()
    _text_page(doc, "Rotated Page", [PARA1])
    doc[0].set_rotation(rotation)
    doc.save(path)
    return path


def blank(path: Path) -> Path:
    doc = pymupdf.open()
    doc.new_page(width=LETTER[0], height=LETTER[1])
    doc.save(path)
    return path


def _draw_table(pg, x: list[float], y: list[float], cells: list[tuple[int, int, int, int, str]], fontsize=10):
    """cells: (col, row, colspan, rowspan, text) on a grid of x/y lines."""
    for c, r, cs, rs, s in cells:
        R = pymupdf.Rect(x[c], y[r], x[c + cs], y[r + rs])
        pg.draw_rect(R, width=0.8)
        if s:
            pg.insert_text((R.x0 + 5, R.y0 + 18), s, fontsize=fontsize)


TABLE_CELLS = [
    (0, 0, 1, 1, "Region"), (1, 0, 1, 1, "Revenue (USD m)"), (2, 0, 1, 1, "Staff"),
    (0, 1, 1, 1, "North"), (1, 1, 1, 1, "1,234.5"), (2, 1, 1, 1, "120"),
    (0, 2, 1, 1, "South"), (1, 2, 1, 1, "(65)"), (2, 2, 1, 1, "1O5"),
    (0, 3, 1, 1, "East"), (1, 3, 1, 1, "12%"), (2, 3, 1, 1, ""),
]


def table_heavy(path: Path) -> Path:
    doc = pymupdf.open()
    pg = doc.new_page(width=LETTER[0], height=LETTER[1])
    pg.insert_text((72, 72), "Regional Results", fontsize=16)
    _draw_table(pg, [72, 222, 372, 522], [100, 130, 160, 190, 220], TABLE_CELLS)
    pg.insert_textbox(pymupdf.Rect(72, 260, 540, 400), PARA2, fontsize=11)
    doc.save(path)
    return path


def multipage_table(path: Path, rows_per_page: int = 20, repeat_header: bool = True) -> Path:
    doc = pymupdf.open()
    x = [72, 272, 472]
    n = 0
    for page_i in range(2):
        pg = doc.new_page(width=LETTER[0], height=LETTER[1])
        top = 560 if page_i == 0 else 40
        n_rows = 8 if page_i == 0 else rows_per_page
        cells = []
        r = 0
        if page_i == 0 or repeat_header:
            cells += [(0, 0, 1, 1, "Item"), (1, 0, 1, 1, "Amount (EUR)")]
            r = 1
        for _ in range(n_rows):
            n += 1
            cells += [(0, r, 1, 1, f"Line {n}"), (1, r, 1, 1, str(100 + n))]
            r += 1
        y = [top + 24 * i for i in range(r + 1)]
        if page_i == 0:
            pg.insert_text((72, 520), "Expenditure Schedule", fontsize=14)
        _draw_table(pg, x, y, cells)
    doc.save(path)
    return path


def encrypted(path: Path, user_pw: str = "secret") -> Path:
    doc = pymupdf.open()
    _text_page(doc, "Confidential", [PARA1])
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw=user_pw)
    return path


def owner_only_encrypted(path: Path) -> Path:
    return encrypted(path, user_pw="")


def corrupted(path: Path) -> Path:
    path.write_bytes(b"%PDF-1.7\n" + bytes(range(256)) * 20 + b"\n%%EOF")
    return path


def truncated(path: Path, src: Path) -> Path:
    data = src.read_bytes()
    path.write_bytes(data[: len(data) // 3])
    return path


def zero_pages(path: Path) -> Path:
    body = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            b"2 0 obj<</Type/Pages/Kids[]/Count 0>>endobj\n")
    xref_pos = len(body)
    body += (b"xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000052 00000 n \n"
             b"trailer<</Size 3/Root 1 0 R>>\nstartxref\n" + str(xref_pos).encode() + b"\n%%EOF\n")
    path.write_bytes(body)
    return path


def empty_file(path: Path) -> Path:
    path.write_bytes(b"")
    return path


def not_a_pdf(path: Path) -> Path:
    path.write_text("this is plain text, not a PDF")
    return path


def large_multipage_table(path: Path, pages: int = 3, rows_per_page: int = 28) -> Path:
    """A 4-column table spanning ``pages`` pages with a repeated header on each page."""
    doc = pymupdf.open()
    x = [60, 200, 330, 440, 552]
    n = 0
    for page_i in range(pages):
        pg = doc.new_page(width=LETTER[0], height=LETTER[1])
        top = 560 if page_i == 0 else 40
        n_rows = 8 if page_i == 0 else rows_per_page
        cells = [(0, 0, 1, 1, "Programme"), (1, 0, 1, 1, "Budget (EUR)"), (2, 0, 1, 1, "Region"),
                 (3, 0, 1, 1, "Status")]
        for r in range(1, n_rows + 1):
            n += 1
            cells += [(0, r, 1, 1, f"Programme line {n}"), (1, r, 1, 1, f"{1000 + 7 * n:,}"),
                      (2, r, 1, 1, ["North", "South", "East", "West"][n % 4]), (3, r, 1, 1, "approved")]
        y = [top + 24 * i for i in range(n_rows + 2)]
        if page_i == 0:
            pg.insert_text((60, 520), "Programme Budget Schedule", fontsize=16)
        _draw_table(pg, x, y, cells, fontsize=9)
    doc.save(path)
    return path
