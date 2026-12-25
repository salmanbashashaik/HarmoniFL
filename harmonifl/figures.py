"""Three figures for the demo and documentation, drawn as standalone SVG from results.json.

privacy_utility.svg  pooled and worst-hospital AUROC against the privacy budget (mean +/- SD)
arms.svg             pooled AUROC for each experiment arm, in pipeline order (mean +/- SD)
reliability.svg      one reliability diagram per arm: observed death rate against mean predicted
                     risk in each decile of the pooled test set (mean +/- SD over seeds)

SVG keeps them sharp in slides and documents; hovering a mark shows its values. Colours are
the first two categorical slots of a validated colour-blind-safe palette; both series are also
labelled directly and use different marker shapes, so colour never carries identity alone.
"""
from __future__ import annotations

import html
import math
import pathlib
import statistics

from .experiments import aggregate

INK, QUIET, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
BLUE, ORANGE = "#257de0", "#f47230"
W, H = 400, 300
FONT = "font-family='system-ui, -apple-system, Segoe UI, sans-serif'"


def _ticks(lo: float, hi: float, step: float = 0.05) -> list[float]:
    start = math.floor(lo / step) * step
    return [round(start + i * step, 4) for i in range(int((hi - start) / step) + 2) if start + i * step <= hi + 1e-9]


def _frame(title: str, subtitle: str, body: str, w: int = W, h: int = H) -> str:
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' {FONT} "
            f"role='img' aria-label='{html.escape(title)}'><rect width='{w}' height='{h}' fill='#ffffff'/>"
            f"<text x='16' y='22' font-size='14' font-weight='600' fill='{INK}'>{html.escape(title)}</text>"
            f"<text x='16' y='39' font-size='11' fill='{QUIET}'>{html.escape(subtitle)}</text>{body}</svg>")


def _find(rows: list[dict], prefix: str) -> dict | None:
    return next((r for r in rows if r["experiment"].startswith(prefix)), None)


def _subtitle(source: str, seeds: int) -> str:
    what = "Synthetic network" if source == "synthetic" else "eICU network" if source == "eicu" else "Network"
    tail = " \u00b7 not clinical evidence" if source == "synthetic" else ""
    return f"{what} \u00b7 mean \u00b1 SD over {seeds} seed{'s' if seeds > 1 else ''}{tail}"


def _declutter(ys: dict[str, float], gap: float = 13.0) -> dict[str, float]:
    """Push end labels apart vertically so none overlap (keeps their order)."""
    names = sorted(ys, key=ys.get)
    out = {names[0]: ys[names[0]]}
    for prev, name in zip(names, names[1:]):
        out[name] = max(ys[name], out[prev] + gap)
    return out


def privacy_utility(agg: list[dict], seeds: int, source: str = "synthetic") -> str:
    dp = sorted((r for r in agg if r["experiment"].startswith("E7")), key=lambda r: r["epsilon_max"])
    ref = _find(agg, "E5")
    if not dp:
        return _frame("AUROC by privacy budget", "no DP runs in this results file", "")
    vals = [v for r in dp for k in ("auroc", "worst") for v in (r[k][0] - (r[k][1] or 0), r[k][0] + (r[k][1] or 0))]
    if ref:
        vals.append(ref["auroc"][0])
    lo, hi = min(vals) - 0.02, max(vals) + 0.02
    x0, x1, y0, y1 = 52, 300, 60, 252
    X = {r["experiment"]: x0 + 20 + i * (x1 - x0 - 40) / max(len(dp) - 1, 1) for i, r in enumerate(dp)}
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)  # noqa: E731
    out = []
    for t in _ticks(lo, hi):
        if lo <= t <= hi:
            out.append(f"<line x1='{x0}' x2='{x1}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='{GRID}'/>"
                       f"<text x='{x0 - 6}' y='{Y(t) + 4:.1f}' font-size='10.5' text-anchor='end' fill='{QUIET}'>{t:.2f}</text>")
    ends = {"pooled": Y(dp[-1]["auroc"][0]), "worst hospital": Y(dp[-1]["worst"][0])}
    if ref:
        ends["no DP"] = Y(ref["auroc"][0])
    label_y = _declutter(ends)
    if ref:
        yr = Y(ref["auroc"][0])
        out.append(f"<line x1='{x0}' x2='{x1}' y1='{yr:.1f}' y2='{yr:.1f}' stroke='{AXIS}' stroke-width='1.5' "
                   f"stroke-dasharray='5 4'><title>No DP (E5): {ref['auroc'][0]:.3f}</title></line>"
                   f"<text x='{x1 + 6}' y='{label_y['no DP'] + 4:.1f}' font-size='11' fill='{QUIET}'>no DP</text>")
    for key, colour, name in (("auroc", BLUE, "pooled"), ("worst", ORANGE, "worst hospital")):
        pts = [(X[r["experiment"]], r[key][0], r[key][1], r["epsilon_max"]) for r in dp]
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f} {Y(m):.1f}" for i, (x, m, _, _) in enumerate(pts))
        out.append(f"<path d='{path}' fill='none' stroke='{colour}' stroke-width='2'/>")
        for x, m, sd, eps in pts:
            tip = f"<title>{name}, eps={eps:.0f}: {m:.3f}" + (f" ± {sd:.3f}" if sd else "") + "</title>"
            if sd:
                out.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='{Y(m - sd):.1f}' y2='{Y(m + sd):.1f}' "
                           f"stroke='{colour}' stroke-width='1.5'/>")
            marker = (f"<circle cx='{x:.1f}' cy='{Y(m):.1f}' r='4.5' fill='{colour}' stroke='#ffffff' stroke-width='2'>"
                      if key == "auroc" else
                      f"<rect x='{x - 4.5:.1f}' y='{Y(m) - 4.5:.1f}' width='9' height='9' rx='1.5' fill='{colour}' "
                      f"stroke='#ffffff' stroke-width='2'>")
            out.append(marker + tip + ("</circle>" if key == "auroc" else "</rect>"))
        out.append(f"<text x='{x1 + 6}' y='{label_y[name] + 4:.1f}' font-size='11' fill='{INK}'>{name}</text>")
    for r in dp:
        out.append(f"<text x='{X[r['experiment']]:.1f}' y='{y1 + 16}' font-size='10.5' text-anchor='middle' "
                   f"fill='{QUIET}'>ε = {r['epsilon_max']:.0f}</text>")
    out.append(f"<line x1='{x0}' x2='{x1}' y1='{y1}' y2='{y1}' stroke='{AXIS}'/>"
               f"<text x='{(x0 + x1) / 2}' y='{H - 12}' font-size='11' text-anchor='middle' fill='{QUIET}'>"
               "patient-level privacy budget (δ = 1e-5)</text>"
               f"<text x='14' y='{(y0 + y1) / 2}' font-size='11' fill='{QUIET}' "
               f"transform='rotate(-90 14 {(y0 + y1) / 2})' text-anchor='middle'>AUROC</text>")
    return _frame("AUROC by privacy budget", _subtitle(source, seeds), "".join(out))


ARMS = [("E1", "Local only"), ("E2", "Centralized"), ("E3", "Flat FedAvg"), ("E4", "Hierarchical"),
        ("E5", "+ SecAgg"), ("E7 patient-level DP eps=8", "+ DP ε=8"), ("E7 patient-level DP eps=3", "+ DP ε=3"),
        ("E7 patient-level DP eps=1", "+ DP ε=1")]


def arms(agg: list[dict], seeds: int, source: str = "synthetic") -> str:
    rows = [(label, r) for prefix, label in ARMS if (r := _find(agg, prefix))]
    if not rows:
        return _frame("Pooled AUROC by experiment arm", "no rows", "")
    vals = [v for _, r in rows for v in (r["auroc"][0] - (r["auroc"][1] or 0), r["auroc"][0] + (r["auroc"][1] or 0))]
    lo, hi = min(vals) - 0.02, max(vals) + 0.02
    x0, x1, y0 = 108, 380, 62
    step = (252 - y0) / max(len(rows) - 1, 1)
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    out = []
    for t in _ticks(lo, hi):
        if lo <= t <= hi:
            out.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{y0 - 10}' y2='{252 + 10}' stroke='{GRID}'/>"
                       f"<text x='{X(t):.1f}' y='{252 + 26}' font-size='10.5' text-anchor='middle' fill='{QUIET}'>{t:.2f}</text>")
    for i, (label, r) in enumerate(rows):
        y, (m, sd) = y0 + i * step, r["auroc"]
        out.append(f"<text x='{x0 - 10}' y='{y + 4:.1f}' font-size='11' text-anchor='end' fill='{INK}'>{label}</text>")
        if sd:
            out.append(f"<line x1='{X(m - sd):.1f}' x2='{X(m + sd):.1f}' y1='{y:.1f}' y2='{y:.1f}' stroke='{BLUE}' "
                       f"stroke-width='1.5'/>")
        tip = f"{label}: {m:.3f}" + (f" ± {sd:.3f}" if sd else "")
        out.append(f"<circle cx='{X(m):.1f}' cy='{y:.1f}' r='4.5' fill='{BLUE}' stroke='#ffffff' stroke-width='2'>"
                   f"<title>{html.escape(tip)}</title></circle>")
    out.append(f"<text x='{(x0 + x1) / 2}' y='{H - 4}' font-size='11' text-anchor='middle' fill='{QUIET}'>pooled AUROC</text>")
    return _frame("Pooled AUROC by experiment arm", _subtitle(source, seeds), "".join(out))


RELIABILITY_ARMS = ARMS + [("E12 DP synthetic data, pooled eps=3", "E12 synthetic ε=3"),
                           ("E12 tree DP synthetic data, pooled eps=3", "E12 tree ε=3")]


def reliability(rows: list[dict], seeds: int, source: str = "synthetic") -> str:
    """Small multiples on one shared scale: per arm, each decile's mean over seeds (± SD of the observed rate)."""
    by: dict[str, list] = {}
    for r in rows:
        if r.get("reliability"):
            by.setdefault(r["experiment"], []).append(r["reliability"])
    curves = [{"experiment": name, "bins": bins} for name, bins in by.items()]
    panels = []
    for prefix, label in RELIABILITY_ARMS:
        if c := _find(curves, prefix):
            pts = [([b[0] for b in col], [b[1] for b in col]) for col in zip(*c["bins"])]
            panels.append((label, [(statistics.fmean(p), statistics.fmean(o),
                                    statistics.stdev(o) if len(o) > 1 else None) for p, o in pts]))
    title = "Predicted vs observed risk by experiment arm"
    if not panels:
        return _frame(title, "no reliability data in this results file", "")
    hi = min(1.0, math.ceil(max(max(p, o + (sd or 0)) for _, c in panels for p, o, sd in c) * 10) / 10)
    nrows = 1 if len(panels) <= 5 else 2
    cols = math.ceil(len(panels) / nrows)
    size, gx, gy, x0, y0 = 100, 24, 40, 52, 72
    w, h = x0 + cols * size + (cols - 1) * gx + 16, y0 + nrows * size + (nrows - 1) * gy + 46
    X = lambda v: v / hi * size  # noqa: E731  (inside a panel, whose group is translated into place)
    Y = lambda v: size - v / hi * size  # noqa: E731
    out = []
    for k, (label, curve) in enumerate(panels):
        out.append(f"<g transform='translate({x0 + (k % cols) * (size + gx)} {y0 + (k // cols) * (size + gy)})'>"
                   f"<text x='0' y='-8' font-size='11' fill='{INK}'>{html.escape(label)}</text>")
        for t in _ticks(0, hi, 0.1 if hi <= 0.4 else 0.2):
            out.append(f"<line x1='0' x2='{size}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' stroke='{GRID}'/>"
                       f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='0' y2='{size}' stroke='{GRID}'/>")
            if k % cols == 0:
                out.append(f"<text x='-5' y='{Y(t) + 3.5:.1f}' font-size='10' text-anchor='end' "
                           f"fill='{QUIET}'>{t:.1f}</text>")
            if k + cols >= len(panels):  # lowest panel in its column
                out.append(f"<text x='{X(t):.1f}' y='{size + 13}' font-size='10' text-anchor='middle' "
                           f"fill='{QUIET}'>{t:.1f}</text>")
        out.append(f"<line x1='{X(0):.1f}' y1='{Y(0):.1f}' x2='{X(hi):.1f}' y2='{Y(hi):.1f}' stroke='{AXIS}' "
                   f"stroke-width='1.5' stroke-dasharray='5 4'><title>perfect calibration</title></line>")
        path = " ".join(f"{'M' if i == 0 else 'L'}{X(p):.1f} {Y(o):.1f}" for i, (p, o, _) in enumerate(curve))
        out.append(f"<path d='{path}' fill='none' stroke='{BLUE}' stroke-width='2'/>")
        for i, (p, o, sd) in enumerate(curve):
            if sd:
                out.append(f"<line x1='{X(p):.1f}' x2='{X(p):.1f}' y1='{Y(max(o - sd, 0)):.1f}' "
                           f"y2='{Y(min(o + sd, hi)):.1f}' stroke='{BLUE}' stroke-width='1.5'/>")
            tip = (f"{label}, risk bin {i + 1} of {len(curve)}: predicted {p:.3f}, observed {o:.3f}"
                   + (f" ± {sd:.3f}" if sd else ""))
            out.append(f"<circle cx='{X(p):.1f}' cy='{Y(o):.1f}' r='4' fill='{BLUE}' stroke='#ffffff' "
                       f"stroke-width='2'><title>{html.escape(tip)}</title></circle>")
        out.append("</g>")
    out.append(f"<text x='{(x0 + w - 16) / 2}' y='{h - 10}' font-size='11' text-anchor='middle' fill='{QUIET}'>"
               "mean predicted risk in each decile of the pooled test set · dashed: perfect calibration</text>"
               f"<text x='14' y='{(y0 + h - 46) / 2}' font-size='11' fill='{QUIET}' "
               f"transform='rotate(-90 14 {(y0 + h - 46) / 2})' text-anchor='middle'>observed death rate</text>")
    return _frame(title, _subtitle(source, seeds), "".join(out), w, h)


def make_figures(out: dict, outdir: str | pathlib.Path) -> None:
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    agg = aggregate(out["rows"])
    seeds = max((a["seeds"] for a in agg), default=1)
    source = out.get("source", "unknown")
    (outdir / "privacy_utility.svg").write_text(privacy_utility(agg, seeds, source))
    (outdir / "arms.svg").write_text(arms(agg, seeds, source))
    (outdir / "reliability.svg").write_text(reliability(out["rows"], seeds, source))
