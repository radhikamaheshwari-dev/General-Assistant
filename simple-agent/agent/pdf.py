"""Turn the text the model wrote (a small subset of Markdown) into a PDF. Used when the agent creates a file whose name ends in .pdf (R20).

Supported: # headings, paragraphs, - / * bullets and 1. numbered lists, **bold**, *italic*, `code`, [text](https://link), | tables |, ``` code blocks ```,
--- lines. Anything else is shown as plain text. HTML in the text is NOT interpreted (it is escaped), so the model cannot inject anything into the PDF.

Fonts: DejaVu Sans if the computer has it (it covers µ ₂ ³ – → and most European languages). Without it the PDF uses Helvetica and characters it does not know are
replaced. Scripts such as Hindi or Chinese need a font that has them and are not supported.
"""
import re
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import HRFlowable, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

# (regular, bold, italic, mono) file names to look for, in these folders
FONT_SETS = [("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf", "DejaVuSansMono.ttf"),
             ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Italic.ttf", "LiberationMono-Regular.ttf")]
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "/usr/share/fonts/TTF", "/usr/share/fonts/truetype/liberation",
             "/usr/share/fonts/liberation", "/Library/Fonts", "/System/Library/Fonts/Supplemental", "C:/Windows/Fonts"]
_fonts = None
SIMPLE = {"\u2011": "-", "\u2010": "-", "\u2212": "-", "\u2192": "->", "\u2190": "<-", "\u2248": "~", "\u2265": ">=", "\u2264": "<=", "\u2713": "v", "\u2022": "-",
          "\u2082": "2", "\u2085": "5", "\u2080": "0", "\u2081": "1", "\u2083": "3", "\u2084": "4", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9"}


def find_fonts():
    """(regular, bold, italic, mono) font names registered with reportlab; the standard Helvetica family when no TrueType font is found. Cached."""
    global _fonts
    if _fonts is None:
        _fonts = ("Helvetica", "Helvetica-Bold", "Helvetica-Oblique", "Courier")
        for i, names in enumerate(FONT_SETS):
            for folder in FONT_DIRS:
                paths = [Path(folder) / n for n in names]
                if all(p.is_file() for p in paths):
                    try:
                        found = [f"PDF{i}-{k}" for k in range(4)]
                        for name, path in zip(found, paths):
                            pdfmetrics.registerFont(TTFont(name, str(path)))
                        pdfmetrics.registerFontFamily(found[0], normal=found[0], bold=found[1], italic=found[2], boldItalic=found[1])
                        _fonts = tuple(found)
                        return _fonts
                    except Exception:
                        pass                                  # an unreadable font file: try the next one
    return _fonts


def plain(text: str, unicode_ok: bool) -> str:
    """Without a TrueType font only Western characters exist: swap the common look-alikes and replace the rest."""
    if unicode_ok:
        return text
    for k, v in SIMPLE.items():
        text = text.replace(k, v)
    return text.encode("cp1252", "replace").decode("cp1252")


def inline(text: str, mono: str) -> str:
    """One line of Markdown -> the small tag language reportlab understands. Everything is escaped first, so tags in the text stay text."""
    text = escape(text)
    text = re.sub(r"`([^`]+)`", rf'<font face="{mono}">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![*\w])\*(?![\s*])(.+?)(?<![\s*])\*(?![*\w])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2" color="#1a56b0">\1</a>', text)
    return text


def render(content: str, title: str = "") -> bytes:
    regular, bold, italic, mono = find_fonts()
    unicode_ok = regular.startswith("PDF")
    base = ParagraphStyle("body", fontName=regular, fontSize=10.5, leading=15, spaceAfter=6, alignment=TA_LEFT)
    styles = {1: ParagraphStyle("h1", parent=base, fontName=bold, fontSize=20, leading=25, spaceBefore=4, spaceAfter=10),
              2: ParagraphStyle("h2", parent=base, fontName=bold, fontSize=14.5, leading=19, spaceBefore=12, spaceAfter=6),
              3: ParagraphStyle("h3", parent=base, fontName=bold, fontSize=11.5, leading=16, spaceBefore=8, spaceAfter=4)}
    item = ParagraphStyle("item", parent=base, spaceAfter=2)
    cell = ParagraphStyle("cell", parent=base, fontSize=8.8, leading=11.5, spaceAfter=0)
    code = ParagraphStyle("code", fontName=mono, fontSize=8.5, leading=11, backColor=colors.HexColor("#f3f4f6"), borderPadding=5, spaceAfter=8, spaceBefore=2)
    width = A4[0] - 4 * cm

    def para(text, style, **kw):
        text = plain(text, unicode_ok)
        try:
            return Paragraph(inline(text, mono), style, **kw)
        except Exception:                                    # badly nested markup: show it as plain text instead of failing the whole PDF
            return Paragraph(escape(text), style, **kw)

    story, buffer = [], []
    lines = content.replace("\r\n", "\n").replace("\t", "    ").split("\n")

    def flush():
        if buffer:
            story.append(para(" ".join(buffer), base))
            buffer.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):                                              # a code block, up to the closing fence
            flush()
            block, i = [], i + 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i]); i += 1
            story.append(Preformatted(plain("\n".join(block), unicode_ok), code))
        elif re.match(r"^#{1,6}\s+\S", stripped):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            story.append(para(stripped[level:].strip(), styles[min(level, 3)]))
        elif re.match(r"^([-*_])(\s*\1){2,}$", stripped):                           # --- or *** : a line
            flush()
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#c9ccd4"), spaceBefore=4, spaceAfter=8))
        elif stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$", lines[i + 1].strip()):
            flush()
            rows = [stripped]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip()); i += 1
            i -= 1
            data = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            cols = max(len(r) for r in data)
            data = [r + [""] * (cols - len(r)) for r in data]
            head = ParagraphStyle("th", parent=cell, fontName=bold)
            table = [[para(c, head if n == 0 else cell) for c in r] for n, r in enumerate(data)]
            t = Table(table, colWidths=[width / cols] * cols, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c9ccd4")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0f5")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            story += [t, Spacer(1, 8)]
        elif re.match(r"^\s*([-*+]|\d+[.)])\s+\S", line):                           # a bullet or numbered item
            flush()
            m = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
            depth = min(len(m.group(1)) // 2, 4)
            marker = "\u2022" if m.group(2) in "-*+" else m.group(2)
            if not unicode_ok and marker == "\u2022":
                marker = "-"
            style = ParagraphStyle("li", parent=item, leftIndent=16 + 14 * depth, bulletIndent=4 + 14 * depth)
            story.append(para(m.group(3), style, bulletText=marker))
        elif not stripped:
            flush()
        else:
            buffer.append(stripped)
        i += 1
    flush()
    if not story:
        story.append(para("(empty)", base))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(regular, 8.5)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawCentredString(A4[0] / 2, 1.1 * cm, f"Page {doc.page}")
        canvas.restoreState()

    out = BytesIO()
    first = next((re.sub(r"^#+\s*", "", l.strip()) for l in lines if l.strip().startswith("#")), "")
    SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                      title=plain(title or first or "Report", unicode_ok), author="AI assistant").build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()