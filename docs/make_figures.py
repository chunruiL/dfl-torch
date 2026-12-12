#!/usr/bin/env python3
"""Generate the README figures: animated SVGs (light and dark themes) and optionally a GIF.

    python docs/make_figures.py          # docs/*.svg
    python docs/make_figures.py --gif    # also docs/pipeline.gif
                                         # (pip install playwright pillow && playwright install chromium)

The animations use SMIL, which GitHub plays in README images (no scripts involved).
Every animation shares one loop period, so the scene stays in sync.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MATH = "'Cambria Math', 'STIX Two Math', 'Latin Modern Math', 'Times New Roman', serif"

PALETTES = {
    "light": dict(
        bg="#ffffff", text="#1f2328", muted="#8c959f", edge="#d0d7de", edge_hi="#3b6fd8", arrow="#57606a",
        pred_fill="#f3f7fe", pred_stroke="#3b6fd8", dec_fill="#effaf4", dec_stroke="#2e9e6b",
        eval_fill="#f4f2fe", eval_stroke="#6a5ae0", node="#d6e0f2", node_stroke="#8a9cc4", node_hi="#8fb0ea",
        out="#5a86c9", out_hi="#2450a8", inp="#fbeec4", inp_stroke="#d9b44a", inp_hi="#f2cf55",
        region="#c4ead5", region_stroke="#2e9e6b", region2="#dedafc", region2_stroke="#6a5ae0",
        loss="#7b68ee", loss_hi="#4b35d8", chip="#f6f8fa", chip_stroke="#8c959f", grad="#d64545",
    ),
    "dark": dict(
        bg="#0d1117", text="#e6edf3", muted="#7d8590", edge="#30363d", edge_hi="#6e9cf0", arrow="#9198a1",
        pred_fill="#0f1a2c", pred_stroke="#4c82e6", dec_fill="#0e2219", dec_stroke="#3fb27f",
        eval_fill="#191530", eval_stroke="#8b7cf0", node="#26344d", node_stroke="#5b7299", node_hi="#4c74c2",
        out="#4c82e6", out_hi="#9dbcff", inp="#3d3312", inp_stroke="#d9b44a", inp_hi="#8a7224",
        region="#1d4a34", region_stroke="#3fb27f", region2="#2c2557", region2_stroke="#8b7cf0",
        loss="#7b68ee", loss_hi="#a596ff", chip="#161b22", chip_stroke="#6e7681", grad="#ff6b6b",
    ),
}


class Timeline:
    """SMIL helpers on a shared loop of `period` seconds. Times are in seconds."""

    def __init__(self, period: float):
        self.T = period

    def f(self, t: float) -> str:
        return f"{min(max(t / self.T, 0.0), 1.0):.4f}"

    def anim(self, attr: str, pts: list[tuple[float, object]]) -> str:
        pts = [(min(max(t, 0.0), self.T), v) for t, v in pts]
        if pts[0][0] > 0:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[-1][0] < self.T:
            pts.append((self.T, pts[-1][1]))
        times = ";".join(self.f(t) for t, _ in pts)
        values = ";".join(str(v) for _, v in pts)
        return (f'<animate attributeName="{attr}" dur="{self.T}s" repeatCount="indefinite" '
                f'calcMode="linear" keyTimes="{times}" values="{values}"/>')

    def anim_transform(self, kind: str, pts: list[tuple[float, str]]) -> str:
        return self.anim("transform", pts).replace("<animate ", f'<animateTransform type="{kind}" ', 1)

    def pulses(self, attr: str, base, windows, ramp: float = 0.15) -> str:
        """Hold `base`, switch to a value during each (start, end, value) window."""
        pts = []
        for start, end, hi in windows:
            pts += [(start - ramp, base), (start, hi), (end, hi), (end + ramp, base)]
        return self.anim(attr, pts)

    def dot(self, path_id: str, start: float, end: float, r: float, fill: str) -> str:
        """A dot that travels along a path during [start, end] and is hidden otherwise."""
        return (f'<circle r="{r}" fill="{fill}" opacity="0">'
                f'<animateMotion dur="{self.T}s" repeatCount="indefinite" calcMode="linear" '
                f'keyPoints="0;0;1;1" keyTimes="0;{self.f(start)};{self.f(end)};1">'
                f'<mpath xlink:href="#{path_id}"/></animateMotion>'
                + self.anim("opacity", [(start - 0.02, 0), (start, 1), (end, 1), (end + 0.02, 0)])
                + "</circle>")


def _svg(w, h, p, title, desc, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" role="img">'
            f"<title>{title}</title><desc>{desc}</desc>"
            f'<rect width="{w}" height="{h}" rx="16" fill="{p["bg"]}"/>{body}</svg>\n')


def _markers(p):
    return (f'<marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{p["arrow"]}"/></marker>'
            f'<marker id="arr-grad" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{p["grad"]}"/></marker>'
            f'<marker id="arr-small" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{p["muted"]}"/></marker>')


def _math(x, y, text, size, fill, anchor="middle", extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{MATH}" font-style="italic" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" {extra}>{text}</text>')


def _pts(points):
    return " ".join(f"{x:g},{y:g}" for x, y in points)


# ----------------------------------------------------------------------------- figure 1
def pipeline_svg(p: dict) -> str:
    tl = Timeline(10.0)
    W, H, out = 1180, 490, []
    add = out.append
    add(f"<defs>{_markers(p)}</defs>")

    # Titles and the one formula per block.
    for x, title in ((255, "Prediction layer"), (672, "Decision layer"), (1010, "Evaluation layer")):
        add(f'<text x="{x}" y="40" font-size="19" font-weight="600" fill="{p["text"]}" text-anchor="middle">{title}</text>')
    add(_math(255, 66, f'ŷ = f<tspan dy="5" font-size="13">θ</tspan><tspan dy="-5">(x)</tspan>', 18, p["text"]))
    add(_math(672, 66, "z*(ŷ)", 18, p["text"]))
    add(_math(1010, 66, "ℒ = cost(z*, y)", 18, p["text"]))

    # Boxes: forward highlight (thicker border), backward highlight (red border).
    def box(x, w, fill, stroke, fwd, back):
        return (f'<rect x="{x}" y="80" width="{w}" height="290" rx="14" fill="{fill}" stroke="{stroke}" stroke-width="2.5">'
                + tl.pulses("stroke", stroke, [(back[0], back[1], p["grad"])])
                + tl.pulses("stroke-width", 2.5, [(fwd[0], fwd[1], 4.5), (back[0], back[1], 4.5)])
                + "</rect>")

    add(box(30, 450, p["pred_fill"], p["pred_stroke"], (0.2, 3.2), (8.3, 9.0)))
    add(box(545, 255, p["dec_fill"], p["dec_stroke"], (3.8, 4.8), (7.2, 7.7)))
    add(box(870, 280, p["eval_fill"], p["eval_stroke"], (5.3, 6.6), (6.6, 7.1)))

    # ---- prediction network
    inputs = [(85, y) for y in (145, 225, 305)]
    h1 = [(190, y) for y in (115, 185, 255, 325)]
    h2 = [(295, y) for y in (115, 185, 255, 325)]
    outs = [(400, y) for y in (145, 225, 305)]
    pairs = [(inputs, h1, (0.6, 1.1)), (h1, h2, (1.4, 1.9)), (h2, outs, (2.2, 2.7))]
    for a_layer, b_layer, _ in pairs:
        for ax, ay in a_layer:
            for bx, by in b_layer:
                add(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}" stroke="{p["edge"]}" stroke-width="1.2"/>')
    for a_layer, b_layer, (s, e) in pairs:  # forward flash, layer by layer
        add(f'<g stroke="{p["edge_hi"]}" stroke-width="1.8" opacity="0">' + tl.pulses("opacity", 0, [(s, e, 0.9)]))
        for ax, ay in a_layer:
            for bx, by in b_layer:
                add(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}"/>')
        add("</g>")
    add(f'<g stroke="{p["grad"]}" stroke-width="1.8" opacity="0">' + tl.pulses("opacity", 0, [(8.5, 9.2, 0.85)]))
    for a_layer, b_layer, _ in pairs:  # backward: every weight is updated
        for ax, ay in a_layer:
            for bx, by in b_layer:
                add(f'<line x1="{ax}" y1="{ay}" x2="{bx}" y2="{by}"/>')
    add("</g>")
    for i, (x, y) in enumerate(inputs):
        add(f'<rect x="{x - 19}" y="{y - 19}" width="38" height="38" rx="7" fill="{p["inp"]}" stroke="{p["inp_stroke"]}" stroke-width="1.5">'
            + tl.pulses("fill", p["inp"], [(0.2, 0.7, p["inp_hi"])]) + "</rect>")
        add(_math(x, y + 6, f'x<tspan dy="4" font-size="12">{i + 1}</tspan>', 18, p["text"]))
    for layer, (s, e) in ((h1, (1.0, 1.5)), (h2, (1.8, 2.3))):
        for x, y in layer:
            add(f'<circle cx="{x}" cy="{y}" r="19" fill="{p["node"]}" stroke="{p["node_stroke"]}" stroke-width="1.5">'
                + tl.pulses("fill", p["node"], [(s, e, p["node_hi"])]) + "</circle>")
    for x, y in outs:
        add(f'<circle cx="{x}" cy="{y}" r="19" fill="{p["out"]}" stroke="{p["out"]}" stroke-width="1.5">'
            + tl.pulses("fill", p["out"], [(2.6, 3.3, p["out_hi"])]) + "</circle>")
    add(f'<path d="M428,126 q8,0 8,8 L436,217 q0,8 8,8 q-8,0 -8,8 L436,316 q0,8 -8,8" fill="none" stroke="{p["muted"]}" stroke-width="1.5"/>')
    add(f'<text x="462" y="233" font-family="{MATH}" font-style="italic" font-size="24" fill="{p["text"]}" text-anchor="middle">ŷ'
        + tl.pulses("fill", p["text"], [(2.6, 3.4, p["edge_hi"])]) + "</text>")

    # ---- arrows between blocks, with a travelling data packet
    add(f'<path id="a1" d="M482,225 L541,225" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
    add(f'<path id="a2" d="M802,225 L866,225" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
    add(tl.dot("a1", 3.2, 3.8, 6, p["out"]))
    add(tl.dot("a2", 4.8, 5.3, 6, p["dec_stroke"]))

    # ---- decision layer: the predicted RHS moves a constraint, so the optimum moves
    add(f'<line x1="590" y1="335" x2="775" y2="335" stroke="{p["muted"]}" stroke-width="1.2" marker-end="url(#arr-small)"/>')
    add(f'<line x1="590" y1="335" x2="590" y2="135" stroke="{p["muted"]}" stroke-width="1.2" marker-end="url(#arr-small)"/>')
    p0 = [(590, 330), (590, 175), (650, 160), (745, 215), (745, 330)]
    p1 = [(590, 330), (590, 175), (650, 160), (705, 192), (705, 330)]
    add(f'<polygon points="{_pts(p0)}" fill="{p["region"]}" stroke="{p["region_stroke"]}" stroke-width="2" stroke-linejoin="round">'
        + tl.anim("points", [(3.9, _pts(p0)), (4.6, _pts(p1)), (9.4, _pts(p1)), (9.9, _pts(p0))]) + "</polygon>")
    zt = [(3.9, (745, 215)), (4.6, (705, 192)), (9.4, (705, 192)), (9.9, (745, 215))]
    # Objective level lines: the first one always touches the optimum z*, so they move with it.
    cx, cy = 705, 192
    ux, uy = 0.94, -0.33  # objective direction
    dx, dy = 0.33, 0.94  # along a level line
    add('<g>' + tl.anim_transform("translate", [(t, f"{x - cx} {y - cy}") for t, (x, y) in zt]))
    for k, op in ((0, 0.9), (1, 0.55), (2, 0.35)):
        px, py = cx - 38 * k * ux, cy - 38 * k * uy
        add(f'<line x1="{px - 75 * dx:.1f}" y1="{py - 75 * dy:.1f}" x2="{px + 75 * dx:.1f}" y2="{py + 75 * dy:.1f}" '
            f'stroke="{p["muted"]}" stroke-width="1.2" stroke-dasharray="4 4" opacity="{op}"/>')
    add("</g>")
    add(f'<circle cx="745" cy="215" r="7" fill="{p["dec_stroke"]}" stroke="{p["bg"]}" stroke-width="2">'
        + tl.anim("cx", [(t, x) for t, (x, _) in zt]) + tl.anim("cy", [(t, y) for t, (_, y) in zt]) + "</circle>")
    add(f'<text x="757" y="205" font-family="{MATH}" font-style="italic" font-size="17" fill="{p["text"]}">z*'
        + tl.anim("x", [(t, x + 12) for t, (x, _) in zt]) + tl.anim("y", [(t, y - 10) for t, (_, y) in zt]) + "</text>")

    # ---- evaluation layer: true y revealed, the decision is corrected (recourse), loss computed
    def m(x, y):  # map decision-plot coordinates into the smaller evaluation plot
        return 900 + 0.75 * (x - 590), 320 + 0.75 * (y - 330)

    add(f'<line x1="900" y1="324" x2="1005" y2="324" stroke="{p["muted"]}" stroke-width="1.2" marker-end="url(#arr-small)"/>')
    add(f'<line x1="900" y1="324" x2="900" y2="170" stroke="{p["muted"]}" stroke-width="1.2" marker-end="url(#arr-small)"/>')
    true_region = [m(*q) for q in [(590, 330), (590, 175), (650, 160), (680, 177.4), (680, 330)]]
    show = [(5.1, 0), (5.5, 1), (9.4, 1), (9.8, 0)]
    add(f'<polygon points="{_pts(true_region)}" fill="{p["region2"]}" stroke="{p["region2_stroke"]}" stroke-width="2" '
        f'stroke-linejoin="round" opacity="0">' + tl.anim("opacity", show) + "</polygon>")
    zx, zy = m(705, 192)
    fx, fy = m(680, 177.4)
    add(f'<circle cx="{zx}" cy="{zy}" r="6" fill="none" stroke="{p["dec_stroke"]}" stroke-width="2" stroke-dasharray="3 2" opacity="0">'
        + tl.anim("opacity", [(5.2, 0), (5.4, 1), (9.4, 1), (9.8, 0)]) + "</circle>")
    add(f'<circle cx="{zx}" cy="{zy}" r="6" fill="{p["region2_stroke"]}" opacity="0">'
        + tl.anim("cx", [(5.6, zx), (6.2, fx)]) + tl.anim("cy", [(5.6, zy), (6.2, fy)])
        + tl.anim("opacity", [(5.5, 0), (5.6, 1), (9.4, 1), (9.8, 0)]) + "</circle>")
    add(f'<path id="a3" d="M1006,230 L1041,230" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
    add(tl.dot("a3", 6.15, 6.35, 5, p["region2_stroke"]))
    add(f'<rect x="1045" y="205" width="70" height="50" rx="10" fill="{p["loss"]}">'
        + tl.pulses("fill", p["loss"], [(6.35, 6.9, p["loss_hi"])]) + "</rect>")
    add(_math(1080, 239, "ℒ", 26, "#ffffff"))
    add(f'<g opacity="0">' + tl.anim("opacity", show)
        + f'<rect x="922" y="392" width="56" height="30" rx="7" fill="{p["chip"]}" stroke="{p["chip_stroke"]}" stroke-width="1.5"/>'
        + _math(950, 413, "y", 19, p["text"])
        + f'<line x1="950" y1="390" x2="950" y2="374" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/></g>')

    # ---- backward pass: gradient of the loss flows back end to end
    add(f'<path id="grad" d="M1080,257 L1080,448 L15,448 L15,225 L27,225" fill="none" stroke="{p["grad"]}" '
        f'stroke-width="2.2" stroke-dasharray="7 6" marker-end="url(#arr-grad)" opacity="0.4">'
        f'<animate attributeName="stroke-dashoffset" from="0" to="-26" dur="1s" repeatCount="indefinite"/>'
        + tl.pulses("opacity", 0.4, [(6.6, 9.0, 1)]) + "</path>")
    add(tl.dot("grad", 6.6, 8.6, 7, p["grad"]))
    add(f'<text x="590" y="476" font-family="{MATH}" font-style="italic" font-size="20" fill="{p["grad"]}" '
        f'text-anchor="middle" opacity="0.55">∇<tspan dy="5" font-size="13">θ</tspan><tspan dy="-5">ℒ</tspan>'
        + tl.pulses("opacity", 0.55, [(6.6, 9.0, 1)]) + "</text>")

    return _svg(W, H, p, "Decision-focused learning: one training step",
                "Features pass through the prediction network to a prediction y-hat; the decision layer solves "
                "a convex problem with y-hat as a parameter; once the true y is revealed the evaluation layer "
                "corrects the decision and computes the loss, whose gradient flows back through both layers "
                "to the network weights.", "".join(out))


# ----------------------------------------------------------------------------- figure 2
def compare_svg(p: dict) -> str:
    tl = Timeline(6.0)
    W, H, out = 800, 420, []
    add = out.append
    add(f"<defs>{_markers(p)}</defs>")

    for row, (yc, name, sub) in enumerate(((105, "MSE", "accuracy-based"), (315, "DFL", "decision-focused"))):
        add(f'<text x="30" y="{yc - 4}" font-size="22" font-weight="700" fill="{p["text"]}">{name}</text>')
        add(f'<text x="30" y="{yc + 18}" font-size="13" fill="{p["muted"]}">{sub}</text>')
        for dy in (-26, 0, 26):  # inputs
            add(f'<rect x="164" y="{yc + dy - 8}" width="16" height="16" rx="3" fill="{p["inp"]}" stroke="{p["inp_stroke"]}"/>')
        add(f'<line x1="184" y1="{yc}" x2="211" y2="{yc}" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
        # network glyph
        add(f'<rect x="215" y="{yc - 48}" width="130" height="96" rx="10" fill="{p["pred_fill"]}" stroke="{p["pred_stroke"]}" stroke-width="2">'
            + tl.pulses("stroke", p["pred_stroke"], [(4.1, 4.7, p["grad"])]) + "</rect>")
        cols = [(245, (-28, 0, 28)), (280, (-28, 0, 28)), (315, (-14, 14))]
        for (x1, ys1), (x2, ys2) in zip(cols, cols[1:]):
            for a in ys1:
                for b in ys2:
                    add(f'<line x1="{x1}" y1="{yc + a}" x2="{x2}" y2="{yc + b}" stroke="{p["edge"]}" stroke-width="1"/>')
        for i, (x, ys) in enumerate(cols):
            for d in ys:
                fill = p["out"] if i == 2 else p["node"]
                add(f'<circle cx="{x}" cy="{yc + d}" r="7" fill="{fill}" stroke="{p["node_stroke"] if i < 2 else p["out"]}"/>')
        add(f'<line x1="347" y1="{yc}" x2="413" y2="{yc}" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
        add(_math(380, yc - 10, "ŷ", 19, p["text"]))

        if row == 0:  # MSE: loss on the prediction itself; the decision layer is not in the loop
            loss_x, loss_w, label, gx = 418, 150, "‖ŷ − y‖²", 493
            fwd = f"M184,{yc} L{loss_x},{yc}"
            t_end = 1.3
        else:  # DFL: prediction -> decision -> evaluation
            add(f'<rect x="418" y="{yc - 42}" width="130" height="84" rx="10" fill="{p["dec_fill"]}" stroke="{p["dec_stroke"]}" stroke-width="2">'
                + tl.pulses("stroke", p["dec_stroke"], [(3.2, 3.7, p["grad"])]) + "</rect>")
            region = [(440, yc + 30), (440, yc - 14), (468, yc - 26), (512, yc - 4), (512, yc + 30)]
            add(f'<polygon points="{_pts(region)}" fill="{p["region"]}" stroke="{p["region_stroke"]}" stroke-width="1.5" stroke-linejoin="round"/>')
            add(f'<circle cx="512" cy="{yc - 4}" r="5" fill="{p["dec_stroke"]}" stroke="{p["bg"]}" stroke-width="1.5"/>')
            add(f'<line x1="550" y1="{yc}" x2="606" y2="{yc}" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
            add(_math(578, yc - 10, "z*", 17, p["text"]))
            loss_x, loss_w, label, gx = 611, 160, "cost(z*, y)", 691
            fwd = f"M184,{yc} L{loss_x},{yc}"
            t_end = 1.9
        add(f'<rect x="{loss_x}" y="{yc - 30}" width="{loss_w}" height="60" rx="10" fill="{p["eval_fill"]}" stroke="{p["eval_stroke"]}" stroke-width="2">'
            + tl.pulses("fill", p["eval_fill"], [(t_end, t_end + 0.5, p["region2"])]) + "</rect>")
        add(_math(loss_x + loss_w / 2, yc + 7, label, 18, p["text"]))
        add(f'<rect x="{gx - 20}" y="{yc - 92}" width="40" height="26" rx="6" fill="{p["chip"]}" stroke="{p["chip_stroke"]}" stroke-width="1.5"/>')
        add(_math(gx, yc - 73, "y", 17, p["text"]))
        add(f'<line x1="{gx}" y1="{yc - 64}" x2="{gx}" y2="{yc - 34}" stroke="{p["arrow"]}" stroke-width="2" marker-end="url(#arr)"/>')
        # forward packet and backward gradient
        add(f'<path id="fwd{row}" d="{fwd}" fill="none" stroke="none"/>')
        add(tl.dot(f"fwd{row}", 0.3, t_end, 5, p["out"]))
        add(f'<path id="back{row}" d="M{gx},{yc + 32} L{gx},{yc + 74} L280,{yc + 74} L280,{yc + 53}" fill="none" '
            f'stroke="{p["grad"]}" stroke-width="2.2" stroke-dasharray="7 6" marker-end="url(#arr-grad)">'
            f'<animate attributeName="stroke-dashoffset" from="0" to="-26" dur="1s" repeatCount="indefinite"/></path>')
        add(tl.dot(f"back{row}", 2.6, 4.2, 6, p["grad"]))
        add(f'<text x="{(gx + 280) / 2:.0f}" y="{yc + 94}" font-family="{MATH}" font-style="italic" font-size="16" '
            f'fill="{p["grad"]}" text-anchor="middle">∇<tspan dy="4" font-size="11">θ</tspan></text>')

    return _svg(W, H, p, "MSE training vs decision-focused training",
                "Top: MSE training compares the prediction with the truth, so the gradient never passes through "
                "the decision layer. Bottom: decision-focused training scores the decision the prediction leads to, "
                "so the gradient flows back through the evaluation and decision layers.", "".join(out))


# ----------------------------------------------------------------------------- output
def render_gif(svg_path: Path, gif_path: Path, period: float, fps: int = 10, width: int = 860):
    from io import BytesIO

    from PIL import Image
    from playwright.sync_api import sync_playwright

    svg = svg_path.read_text()
    frames = []
    with sync_playwright() as pw:
        # CHROMIUM_PATH: use an existing Chromium instead of the one `playwright install` downloads.
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        page = browser.new_page(viewport={"width": 1180, "height": 490})
        page.set_content(f"<html><body style='margin:0;background:#fff'>{svg}</body></html>")
        el = page.query_selector("svg")
        page.evaluate("() => document.querySelector('svg').pauseAnimations()")
        for i in range(int(period * fps)):
            page.evaluate(f"() => document.querySelector('svg').setCurrentTime({i / fps})")
            img = Image.open(BytesIO(el.screenshot())).convert("RGB")
            img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
            frames.append(img.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
        browser.close()
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gif", action="store_true", help="also render docs/pipeline.gif")
    args = ap.parse_args()
    for theme, pal in PALETTES.items():
        (HERE / f"pipeline-{theme}.svg").write_text(pipeline_svg(pal))
        (HERE / f"mse-vs-dfl-{theme}.svg").write_text(compare_svg(pal))
    print("wrote", ", ".join(sorted(p.name for p in HERE.glob("*.svg"))))
    if args.gif:
        render_gif(HERE / "pipeline-light.svg", HERE / "pipeline.gif", period=10.0)
        print("wrote pipeline.gif")


if __name__ == "__main__":
    main()
