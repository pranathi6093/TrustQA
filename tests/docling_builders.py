"""Build real docling-core ``DoclingDocument`` objects without Docling's models,
so the adapter can be tested against the installed docling-core types."""

from __future__ import annotations

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
)

H = 792.0


def bl(l, t, r, b):
    """Bottom-left-origin box given in TOP-LEFT terms (y0=top, y1=bottom) for readability."""
    return BoundingBox(l=l, t=H - t, r=r, b=H - b, coord_origin=CoordOrigin.BOTTOMLEFT)


def prov(page, box, n=1):
    return ProvenanceItem(page_no=page, bbox=box, charspan=(0, n))


def report_document(pages: int = 1, width: float = 612, height: float = 792) -> DoclingDocument:
    d = DoclingDocument(name="report")
    for p in range(1, pages + 1):
        d.add_page(page_no=p, size=Size(width=width, height=height))
    return d


def add_basic_content(d: DoclingDocument) -> DoclingDocument:
    d.add_text(DocItemLabel.TITLE, "Annual Report 2025", prov=prov(1, bl(72, 50, 250, 78)))
    d.add_text(DocItemLabel.PAGE_HEADER, "Institute Confidential", prov=prov(1, bl(400, 20, 540, 32)),
               content_layer=ContentLayer.FURNITURE)
    d.add_heading("Financial Performance", level=1, prov=prov(1, bl(72, 92, 300, 110)))
    d.add_text(DocItemLabel.TEXT, "TrustQA verifies every answer against its sources.",
               prov=prov(1, bl(72, 120, 531, 135)))
    group = d.add_list_group()
    d.add_list_item("Research spending rose sharply", prov=prov(1, bl(90, 140, 400, 152)), parent=group)
    return d


def add_spanning_table(d: DoclingDocument, page: int = 1, top: float = 300) -> None:
    cap = d.add_text(DocItemLabel.CAPTION, "Table 1: Revenue (all figures in USD millions)",
                     prov=prov(page, bl(72, top - 20, 400, top - 8)))
    cells = [
        TableCell(text="Region", start_row_offset_idx=0, end_row_offset_idx=2, start_col_offset_idx=0,
                  end_col_offset_idx=1, row_span=2, col_span=1, column_header=True),
        TableCell(text="Revenue", start_row_offset_idx=0, end_row_offset_idx=1, start_col_offset_idx=1,
                  end_col_offset_idx=3, row_span=1, col_span=2, column_header=True),
        TableCell(text="2024", start_row_offset_idx=1, end_row_offset_idx=2, start_col_offset_idx=1,
                  end_col_offset_idx=2, column_header=True),
        TableCell(text="2025", start_row_offset_idx=1, end_row_offset_idx=2, start_col_offset_idx=2,
                  end_col_offset_idx=3, column_header=True),
        TableCell(text="North", start_row_offset_idx=2, end_row_offset_idx=3, start_col_offset_idx=0,
                  end_col_offset_idx=1),
        TableCell(text="50", start_row_offset_idx=2, end_row_offset_idx=3, start_col_offset_idx=1,
                  end_col_offset_idx=2),
        TableCell(text="6S", start_row_offset_idx=2, end_row_offset_idx=3, start_col_offset_idx=2,
                  end_col_offset_idx=3),
    ]
    d.add_table(data=TableData(table_cells=cells, num_rows=3, num_cols=3), caption=cap,
                prov=prov(page, bl(72, top, 400, top + 90)))
