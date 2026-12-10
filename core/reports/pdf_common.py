"""Shared ReportLab primitives for Fortis PDF renderers.

Registers a Unicode TTF (DejaVu from matplotlib's bundled fonts, already a
project dependency) so bullets, em dashes, long control IDs and non-Latin
text render — and extract — correctly. Provides escaped, wrapping paragraph
and table helpers: every model-derived string must pass through these so
ReportLab's small XML parser cannot be confused by `<` or `&`.
"""
import os
from functools import lru_cache

_FALLBACK = {
    "regular": "Helvetica",
    "bold": "Helvetica-Bold",
    "italic": "Helvetica-Oblique",
    "mono": "Courier",
}


def escape(text) -> str:
    text = str(text or "")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


@lru_cache(maxsize=1)
def font_family():
    """Register DejaVu TTFs and return the font-name mapping for styles."""
    try:
        from matplotlib import get_data_path
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        base = os.path.join(get_data_path(), "fonts", "ttf")
        fonts = {
            "FTSans": "DejaVuSans.ttf",
            "FTSans-Bold": "DejaVuSans-Bold.ttf",
            "FTSans-Oblique": "DejaVuSans-Oblique.ttf",
            "FTMono": "DejaVuSansMono.ttf",
        }
        for name, filename in fonts.items():
            path = os.path.join(base, filename)
            if not os.path.isfile(path):
                return dict(_FALLBACK)
            try:
                pdfmetrics.registerFont(TTFont(name, path))
            except Exception:
                pass
        try:
            pdfmetrics.registerFontFamily(
                "FTSans",
                normal="FTSans",
                bold="FTSans-Bold",
                italic="FTSans-Oblique",
                boldItalic="FTSans-Bold",
            )
        except Exception:
            pass
        return {
            "regular": "FTSans",
            "bold": "FTSans-Bold",
            "italic": "FTSans-Oblique",
            "mono": "FTMono",
        }
    except Exception:
        return dict(_FALLBACK)


def style_sheet():
    """Sample style sheet with the registered font family applied."""
    from reportlab.lib.styles import getSampleStyleSheet

    sheet = getSampleStyleSheet()
    fonts = font_family()
    for name in (
        "Normal", "BodyText", "Title", "Heading1", "Heading2", "Heading3",
        "Heading4", "Code", "Definition",
    ):
        if name in sheet:
            if name.startswith(("Title", "Heading")):
                sheet[name].fontName = fonts["bold"]
            elif name == "Code":
                sheet[name].fontName = fonts["mono"]
            else:
                sheet[name].fontName = fonts["regular"]
    return sheet


def cell_style(base=None):
    from reportlab.lib.styles import ParagraphStyle

    fonts = font_family()
    return ParagraphStyle(
        name="EvalCell",
        parent=base,
        fontName=fonts["regular"],
        fontSize=8.5,
        leading=10.5,
        wordWrap="CJK",
    )


def cell(text, style):
    """Escaped, wrapping table cell."""
    from reportlab.platypus import Paragraph

    return Paragraph(escape(text), style)


def make_table(header, rows, available_width, cell_paragraph_style, weights=None):
    """LongTable of wrapping paragraphs with proportional column widths.

    header: list of header strings (or [] for no header row)
    rows: list of row lists; cells are strings (escaped) or flowables
    weights: optional per-column weights; derived from content length
    """
    from reportlab.lib import colors
    from reportlab.platypus import LongTable, Paragraph, TableStyle

    ncols = max([len(header)] + [len(r) for r in rows], default=0)
    if not ncols:
        return None

    def _fit(cells):
        cells = list(cells) + [""] * (ncols - len(cells))
        for i, value in enumerate(cells):
            if isinstance(value, str):
                cells[i] = cell(value, cell_paragraph_style)
        return cells

    data = []
    if header:
        data.append(_fit(header))
    for row in rows:
        data.append(_fit(row))

    if weights is None:
        weights = []
        for cidx in range(ncols):
            longest = 1
            samples = ([header[cidx]] if header and cidx < len(header) else [])
            samples += [r[cidx] if cidx < len(r) else "" for r in rows]
            for sample in samples:
                if isinstance(sample, str):
                    longest = max(longest, len(sample))
            weights.append(min(max(longest, 3), 60))
    total = float(sum(weights) or 1)
    widths = [available_width * w / total for w in weights]

    table = LongTable(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey))
    table.setStyle(TableStyle(style))
    return table


def wrap_code_lines(text, width=84):
    """Hard-wrap code/diagram lines so XPreformatted cannot overflow the
    page: reportlab preserves line breaks but never reflows unbreakable
    tokens."""
    lines = []
    for line in (str(text or "").splitlines() or [""]):
        if not line:
            lines.append("")
            continue
        while len(line) > width:
            lines.append(line[:width])
            line = line[width:]
        lines.append(line)
    return "\n".join(lines) if lines else " "


def hr_flowable():
    from reportlab.lib import colors
    from reportlab.platypus import HRFlowable

    return HRFlowable(
        width="100%", thickness=0.5, color=colors.grey,
        spaceBefore=2, spaceAfter=6,
    )
