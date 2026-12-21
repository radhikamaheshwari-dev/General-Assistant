"""Pictures the agent shows beside the chat (R17, R18): charts, diagrams, dashboards, visual explainers.

Two ways to make one:
  * make_chart  - the model gives NUMBERS and this file draws the chart (bar, line or pie) as SVG. The drawing is exact because it is computed here.
  * show_visual - the model writes an SVG or HTML page itself (a diagram, a dashboard, an explainer).

Both are saved per conversation (SQLite table `visuals`) and served by main.py inside a locked box: an iframe with sandbox="allow-scripts"
(no access to this page) AND a Content-Security-Policy that forbids every network request, so a page the model wrote cannot reach the internet.
"""
import math
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from xml.sax.saxutils import escape

MAX_CHARS = 24_000                      # most characters of a page the model may write (it is also sent back to the model in the history: kept small)
MAX_POINTS = 40
# Categorical colors, in this fixed order (the validated default palette of the dataviz method: blue, orange, aqua, yellow, magenta, green, violet, red)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID, AXIS, FONT = "#191919", "#666666", "#e6e8ec", "#c9ccd4", "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
W = 720


def fmt(v: float) -> str:
    """A number as a person writes it: 1,234 / 12.5 / 12K / 3.4M."""
    if abs(v) >= 1_000_000:
        return f"{v / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if abs(v) >= 10_000:
        return f"{v / 1_000:.1f}".rstrip("0").rstrip(".") + "K"
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round axis values that cover lo..hi, for example 0, 20, 40, 60."""
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag + 1e-12)
    start, end = math.floor(lo / step + 1e-9) * step, math.ceil(hi / step - 1e-9) * step
    return [round(start + i * step, 10) for i in range(int(round((end - start) / step)) + 1)]


def short(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n - 1] + "…"


def check_chart(kind, labels, series):
    """Plain-language errors for the model (they go back to it as the tool's result)."""
    if kind not in ("bar", "line", "pie"):
        raise ValueError("kind must be 'bar', 'line' or 'pie'")
    if not labels or len(labels) > MAX_POINTS:
        raise ValueError(f"give between 1 and {MAX_POINTS} labels")
    if not 1 <= len(series) <= 4:
        raise ValueError("a chart can show 1 to 4 series")
    for name, values in series:
        if len(values) != len(labels):
            raise ValueError(f"'{name or 'values'}' has {len(values)} numbers but there are {len(labels)} labels: every label needs exactly one number")
        if any(not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v) for v in values):
            raise ValueError("every value must be a real number (no empty, NaN or infinite values): use only numbers you actually found")
    if kind == "pie":
        if len(series) != 1:
            raise ValueError("a pie chart shows one series")
        if len(labels) > 8:
            raise ValueError("a pie chart can show at most 8 slices: put the small ones together as 'Other'")
        if any(v < 0 for v in series[0][1]) or sum(series[0][1]) <= 0:
            raise ValueError("pie values must not be negative and must add up to more than 0")


def render_chart(kind: str, title: str, labels: list[str], series: list[tuple[str, list[float]]], unit: str = "") -> str:
    """The chart as HTML: an SVG picture plus a 'data table' fold-out (so it can be read without the colors). Raises ValueError on bad data."""
    check_chart(kind, labels, series)
    svg = (pie_svg if kind == "pie" else line_svg if kind == "line" else bar_svg)(title, labels, series, unit)
    head = "".join(f"<th>{escape(n)}</th>" for n in ["", *[(name or unit or "value") for name, _ in series]])
    rows = "".join(f"<tr><th>{escape(str(l))}</th>" + "".join(f"<td>{escape(fmt(v[i]))}</td>" for _, v in series) + "</tr>" for i, l in enumerate(labels))
    return (f'<figure class="chart">{svg}</figure><details class="data"><summary>Show the data as a table</summary>'
            f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></details>")


def frame(title, unit, body, height, desc, series_names):
    legend = ""
    if len(series_names) > 1:                                          # a legend for 2 or more series; one series is named by the title
        x, items = 64, []
        for i, name in enumerate(series_names):
            items.append(f'<rect x="{x}" y="{height - 26}" width="12" height="12" rx="2" fill="{PALETTE[i]}"/>'
                         f'<text x="{x + 18}" y="{height - 16}" font-size="12" fill="{INK}">{escape(short(name or f"Series {i + 1}", 24))}</text>')
            x += 38 + 7 * min(len(name or f"Series {i + 1}"), 24)
        legend = "".join(items)
    sub = f'<text x="24" y="50" font-size="12" fill="{MUTED}">{escape(unit)}</text>' if unit else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="100%" role="img" aria-label="{escape(title, {chr(34): "&quot;"})}" '
            f'font-family="{FONT}"><title>{escape(title)}</title><desc>{escape(desc)}</desc><rect width="{W}" height="{height}" fill="#ffffff"/>'
            f'<text x="24" y="30" font-size="16" font-weight="600" fill="{INK}">{escape(short(title, 80))}</text>{sub}{body}{legend}</svg>')


def describe(kind, labels, series, unit):
    parts = [f"{kind.capitalize()} chart" + (f" in {unit}" if unit else "") + "."]
    for name, vals in series:
        parts.append((f"{name}: " if name else "") + "; ".join(f"{l}: {fmt(v)}" for l, v in zip(labels, vals)) + ".")
    return " ".join(parts)


def axes(labels, series, height, rotate):
    """Gridlines, y-axis numbers and the geometry both bar and line charts share. Returns (svg, left, right, top, bottom, y(value))."""
    lo = min(0, min(min(v) for _, v in series))
    hi = max(0, max(max(v) for _, v in series)) or 1
    ticks = nice_ticks(lo, hi)
    lo, hi = ticks[0], ticks[-1]
    left, right, top = 64, W - 24, 66
    bottom = height - (44 if len(series) > 1 else 18) - (62 if rotate else 34)
    y = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)
    out = [f'<line x1="{left}" x2="{right}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID if t else AXIS}" stroke-width="1"/>'
           f'<text x="{left - 8}" y="{y(t) + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{escape(fmt(t))}</text>' for t in ticks]
    return "".join(out), left, right, top, bottom, y


def x_labels(labels, centers, bottom, rotate):
    out = []
    for l, cx in zip(labels, centers):
        text = escape(short(str(l), 16 if rotate else 14))
        if rotate:
            out.append(f'<text x="{cx:.1f}" y="{bottom + 14}" font-size="11" fill="{MUTED}" text-anchor="end" transform="rotate(-35 {cx:.1f} {bottom + 14})">'
                       f"<title>{escape(str(l))}</title>{text}</text>")
        else:
            out.append(f'<text x="{cx:.1f}" y="{bottom + 18}" font-size="11" fill="{MUTED}" text-anchor="middle"><title>{escape(str(l))}</title>{text}</text>')
    return "".join(out)


def bar_svg(title, labels, series, unit):
    n, k = len(labels), len(series)
    rotate = n > 6 or max(len(str(l)) for l in labels) > 12
    height = 430 if rotate else 400
    grid, left, right, top, bottom, y = axes(labels, series, height, rotate)
    slot = (right - left) / n
    thick = max(4, min(24, (slot * 0.7 - 2 * (k - 1)) / k))       # bars are at most 24 px thick, and the rest of the slot stays empty
    marks, base = [], y(0)
    for i in range(n):
        cx = left + (i + 0.5) * slot
        x0 = cx - (k * thick + 2 * (k - 1)) / 2
        for j, (name, vals) in enumerate(series):
            v, x = vals[i], x0 + j * (thick + 2)
            top_y = y(v)
            h = abs(base - top_y)
            r = min(4, h)                                              # 4 px rounded at the data end, flat on the baseline
            if v >= 0:
                path = f"M{x:.1f},{base:.1f}V{top_y + r:.1f}Q{x:.1f},{top_y:.1f} {x + r:.1f},{top_y:.1f}H{x + thick - r:.1f}Q{x + thick:.1f},{top_y:.1f} {x + thick:.1f},{top_y + r:.1f}V{base:.1f}Z"
                ly = top_y - 6
            else:
                path = f"M{x:.1f},{base:.1f}V{top_y - r:.1f}Q{x:.1f},{top_y:.1f} {x + r:.1f},{top_y:.1f}H{x + thick - r:.1f}Q{x + thick:.1f},{top_y:.1f} {x + thick:.1f},{top_y - r:.1f}V{base:.1f}Z"
                ly = top_y + 14
            tip = f"{labels[i]}{' - ' + name if name else ''}: {fmt(v)}{' ' + unit if unit else ''}"
            marks.append(f'<path d="{path}" fill="{PALETTE[j]}"><title>{escape(tip)}</title></path>')
            if k == 1 and slot >= 34:                                  # a value above each bar when there is room; with several series the data table carries them
                marks.append(f'<text x="{x + thick / 2:.1f}" y="{ly:.1f}" font-size="11" font-weight="600" fill="{INK}" text-anchor="middle">{escape(fmt(v))}</text>')
    centers = [left + (i + 0.5) * slot for i in range(n)]
    body = grid + "".join(marks) + x_labels(labels, centers, bottom, rotate)
    return frame(title, unit, body, height, describe("bar", labels, series, unit), [s for s, _ in series])


def line_svg(title, labels, series, unit):
    n = len(labels)
    rotate = n > 6 or max(len(str(l)) for l in labels) > 12
    height = 430 if rotate else 400
    grid, left, right, top, bottom, y = axes(labels, series, height, rotate)
    slot = (right - left) / n
    xs = [left + (i + 0.5) * slot for i in range(n)]
    marks = []
    for j, (name, vals) in enumerate(series):
        color = PALETTE[j]
        if n > 1:
            marks.append(f'<polyline points="{" ".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, vals))}" fill="none" stroke="{color}" stroke-width="2" '
                         f'stroke-linejoin="round" stroke-linecap="round"/>')
        peak = max(range(n), key=lambda i: vals[i])
        for i, (x, v) in enumerate(zip(xs, vals)):
            tip = f"{labels[i]}{' - ' + name if name else ''}: {fmt(v)}{' ' + unit if unit else ''}"
            marks.append(f'<circle cx="{x:.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"><title>{escape(tip)}</title></circle>')
            if len(series) == 1 and i in (n - 1, peak):              # label the end and the highest point only, never every point
                marks.append(f'<text x="{x:.1f}" y="{y(v) - 10:.1f}" font-size="11" font-weight="600" fill="{INK}" text-anchor="middle">{escape(fmt(v))}</text>')
        if len(series) > 1:
            marks.append(f'<text x="{xs[-1]:.1f}" y="{y(vals[-1]) - 10:.1f}" font-size="11" font-weight="600" fill="{INK}" text-anchor="middle">{escape(fmt(vals[-1]))}</text>')
    body = grid + "".join(marks) + x_labels(labels, xs, bottom, rotate)
    return frame(title, unit, body, height, describe("line", labels, series, unit), [s for s, _ in series])


def pie_svg(title, labels, series, unit):
    name, vals = series[0]
    total, n = sum(vals), len(labels)
    height = max(400, 120 + 28 * n + 30)
    cx, cy, r = 190, 70 + (height - 70) / 2, 120
    angle, slices, legend = -math.pi / 2, [], []
    for i, (l, v) in enumerate(zip(labels, vals)):
        frac = v / total
        a2 = angle + frac * 2 * math.pi
        x1, y1, x2, y2 = cx + r * math.cos(angle), cy + r * math.sin(angle), cx + r * math.cos(a2), cy + r * math.sin(a2)
        tip = f"{l}: {fmt(v)}{' ' + unit if unit else ''} ({frac * 100:.1f}%)"
        if frac >= 0.9999:
            slices.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{PALETTE[i]}" stroke="#ffffff" stroke-width="2"><title>{escape(tip)}</title></circle>')
        elif frac > 0:
            slices.append(f'<path d="M{cx},{cy}L{x1:.1f},{y1:.1f}A{r},{r} 0 {1 if frac > 0.5 else 0} 1 {x2:.1f},{y2:.1f}Z" fill="{PALETTE[i]}" stroke="#ffffff" '
                          f'stroke-width="2"><title>{escape(tip)}</title></path>')
        ly = 96 + i * 28
        legend.append(f'<rect x="380" y="{ly - 10}" width="12" height="12" rx="2" fill="{PALETTE[i]}"/>'
                      f'<text x="400" y="{ly}" font-size="12.5" fill="{INK}">{escape(short(str(l), 24))}</text>'
                      f'<text x="{W - 24}" y="{ly}" font-size="12.5" fill="{MUTED}" text-anchor="end">{escape(fmt(v))} · {frac * 100:.1f}%</text>')
        angle = a2
    return frame(title, unit, "".join(slices) + "".join(legend), height, describe("pie", labels, series, unit), [])


# ---- pages the model writes (show_visual) and the saved pictures ------------------------------------------------------------------------------------
def check_page(title: str, page: str) -> str:
    """Returns the cleaned page, or raises ValueError with a plain message."""
    page = (page or "").strip()
    if not (title or "").strip():
        raise ValueError("give the picture a title")
    if not page.startswith("<"):
        raise ValueError("html must be an SVG (starting with <svg ...>) or an HTML page / fragment (starting with a tag)")
    if len(page) > MAX_CHARS:
        raise ValueError(f"the page is {len(page):,} characters; the limit is {MAX_CHARS:,}. Make it simpler (fewer elements, shorter text) and call the tool again")
    return page


def kind_of(page: str) -> str:
    return "svg" if page.lstrip().lower().startswith("<svg") else "html"


STYLE = ("body{margin:0;padding:12px;font:15px/1.5 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#191919;background:#fff}"
         "svg{max-width:100%;height:auto}figure{margin:0}details.data{margin:10px 4px 0;font-size:13px;color:#444}details.data summary{cursor:pointer}"
         "table{border-collapse:collapse;margin-top:8px}th,td{border:1px solid #d5d8de;padding:3px 10px;text-align:right}th:first-child{text-align:left}"
         "thead th{background:#eef0f5}")


def as_document(title: str, page: str) -> str:
    """What the browser is given. A complete HTML document is kept as it is; anything else is wrapped in a plain page."""
    if re.match(r"(?is)\s*(<!doctype|<html)", page):
        return page
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(title)}</title><style>{STYLE}</style></head><body>{page}</body></html>")


class VisualStore:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS visuals (thread_id TEXT, n INTEGER, title TEXT, kind TEXT, content TEXT, created REAL, PRIMARY KEY (thread_id, n))")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, thread_id: str, title: str, kind: str, content: str) -> str:
        n = (self._run("SELECT MAX(n) FROM visuals WHERE thread_id = ?", (thread_id,))[0][0] or 0) + 1
        self._run("INSERT INTO visuals VALUES (?, ?, ?, ?, ?, ?)", (thread_id, n, title, kind, content, time.time()))
        return f"v{n}"

    def get(self, thread_id: str, vid: str) -> dict | None:
        m = re.fullmatch(r"v(\d{1,6})", vid or "")
        rows = self._run("SELECT title, kind, content FROM visuals WHERE thread_id = ? AND n = ?", (thread_id, int(m.group(1)))) if m else []
        return {"id": vid, "title": rows[0][0], "kind": rows[0][1], "content": rows[0][2]} if rows else None

    def list(self, thread_id: str) -> list[dict]:
        return [{"id": f"v{n}", "title": t, "kind": k} for n, t, k in self._run("SELECT n, title, kind FROM visuals WHERE thread_id = ? ORDER BY n", (thread_id,))]


_store: VisualStore | None = None


def set_store(store: VisualStore | None):
    global _store
    _store = store


def get_store() -> VisualStore:
    if _store is None:
        raise RuntimeError("The visual store is not set up (it is created by build_agent).")
    return _store