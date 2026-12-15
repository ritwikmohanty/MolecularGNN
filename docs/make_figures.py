"""Generate every figure in docs/figures/ as SVG.

Diagrams are laid out programmatically so they stay editable; charts are drawn
from the run logs in backend/experiments/runs/, so a figure can never drift
away from the numbers it is supposed to show.

Pure standard library: no matplotlib, no network access.

Usage:
  python docs/make_figures.py
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / 'backend' / 'experiments' / 'runs'
OUT_DIR = Path(__file__).resolve().parent / 'figures'

# --- palette ---
# Chosen to stay legible on both light and dark GitHub themes, which is why
# every figure paints its own background instead of inheriting the page's.
BG = '#fbfcfe'
PANEL = '#ffffff'
INK = '#0f172a'
MUTED = '#64748b'
LINE = '#cbd5e1'
GRID = '#e8edf3'

ACCENT = '#4f46e5'      # proposed model
ACCENT_SOFT = '#eef2ff'
SERIES = {
    'gcn': '#0ea5e9',
    'gat': '#14b8a6',
    'mpnn': '#f59e0b',
    'proposed': ACCENT,
}
LABELS = {
    'gcn': 'GCN',
    'gat': 'GAT',
    'mpnn': 'MPNN',
    'proposed': 'EdgeAwareAttentiveGNN',
}
SHORT = {'gcn': 'GCN', 'gat': 'GAT', 'mpnn': 'MPNN', 'proposed': 'Ours'}
ORDER = ['gcn', 'gat', 'mpnn', 'proposed']

SANS = "ui-sans-serif,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace"

DATASET_META = {
    'esol': ('ESOL', 'RMSE (log mol/L)', 'lower'),
    'bbbp': ('BBBP', 'ROC-AUC', 'higher'),
    'tox21': ('Tox21', 'mean ROC-AUC', 'higher'),
    'hiv': ('HIV', 'ROC-AUC', 'higher'),
}


# --- tiny SVG helpers ---
class Svg:
    def __init__(self, width: int, height: int, bg: str = BG):
        self.w, self.h = width, height
        self.parts: list[str] = []
        self.defs: list[str] = []
        self.rect(0, 0, width, height, fill=bg)

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def rect(self, x, y, w, h, *, fill=PANEL, stroke=None, rx=0, sw=1, opacity=None):
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'width="{w:.1f}"', f'height="{h:.1f}"',
                 f'fill="{fill}"']
        if rx:
            attrs.append(f'rx="{rx}"')
        if stroke:
            attrs += [f'stroke="{stroke}"', f'stroke-width="{sw}"']
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        self.add(f'<rect {" ".join(attrs)}/>')

    def text(self, x, y, s, *, size=13, fill=INK, anchor='start', weight='400',
             family=SANS, opacity=None, style=None):
        attrs = [f'x="{x:.1f}"', f'y="{y:.1f}"', f'font-family="{family}"',
                 f'font-size="{size}"', f'fill="{fill}"', f'font-weight="{weight}"']
        if anchor != 'start':
            attrs.append(f'text-anchor="{anchor}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        if style:
            attrs.append(f'font-style="{style}"')
        self.add(f'<text {" ".join(attrs)}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, *, stroke=LINE, sw=1, dash=None, cap='round'):
        attrs = [f'x1="{x1:.1f}"', f'y1="{y1:.1f}"', f'x2="{x2:.1f}"', f'y2="{y2:.1f}"',
                 f'stroke="{stroke}"', f'stroke-width="{sw}"', f'stroke-linecap="{cap}"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add(f'<line {" ".join(attrs)}/>')

    def path(self, d, *, stroke=LINE, fill='none', sw=1, dash=None):
        attrs = [f'd="{d}"', f'fill="{fill}"', f'stroke="{stroke}"', f'stroke-width="{sw}"',
                 'stroke-linejoin="round"', 'stroke-linecap="round"']
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add(f'<path {" ".join(attrs)}/>')

    def circle(self, cx, cy, r, *, fill=ACCENT, stroke=None, sw=1):
        attrs = [f'cx="{cx:.1f}"', f'cy="{cy:.1f}"', f'r="{r:.1f}"', f'fill="{fill}"']
        if stroke:
            attrs += [f'stroke="{stroke}"', f'stroke-width="{sw}"']
        self.add(f'<circle {" ".join(attrs)}/>')

    def arrow_down(self, x, y1, y2, *, stroke=MUTED, sw=1.6, label=None):
        """Vertical arrow with an optional tensor-shape label beside it."""
        self.line(x, y1, x, y2 - 7, stroke=stroke, sw=sw)
        self.path(f'M {x - 4.5:.1f} {y2 - 7.5:.1f} L {x:.1f} {y2:.1f} '
                  f'L {x + 4.5:.1f} {y2 - 7.5:.1f} Z', fill=stroke, stroke=stroke, sw=1)
        if label:
            self.text(x + 11, (y1 + y2) / 2 + 4, label, size=11.5, fill=MUTED, family=MONO)

    def render(self) -> str:
        defs = f'<defs>{"".join(self.defs)}</defs>' if self.defs else ''
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img">\n'
            f'{defs}\n' + '\n'.join(self.parts) + '\n</svg>\n'
        )

    def save(self, name: str) -> Path:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        p = OUT_DIR / name
        p.write_text(self.render())
        return p


def card(svg: Svg, x, y, w, h, title, *, accent=False, rx=10):
    """A labelled panel. Returns the y of the first free line inside it."""
    stroke = ACCENT if accent else LINE
    svg.rect(x, y, w, h, fill=ACCENT_SOFT if accent else PANEL,
             stroke=stroke, rx=rx, sw=1.6 if accent else 1.2)
    svg.text(x + 16, y + 24, title, size=13.5, weight='650',
             fill=ACCENT if accent else INK)
    return y + 44


# --- data loading ---
def load_runs() -> list[dict]:
    if not RUN_DIR.exists():
        return []
    runs = []
    for p in sorted(RUN_DIR.glob('*.json')):
        try:
            runs.append(json.loads(p.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return [r for r in runs if r.get('test_metric') is not None]


def group_by_dataset(runs: list[dict]) -> dict[str, dict[str, list[dict]]]:
    out: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        out[r['dataset']][r['model']].append(r)
    return out


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values spanning [lo, hi]."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        step = mag * mult
        if step >= raw:
            break
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


# --- figure 1: model architecture ---
def fig_architecture() -> Path:
    W = 940
    svg = Svg(W, 1210)
    cx = W / 2

    svg.text(40, 46, 'EdgeAwareAttentiveGNN', size=24, weight='700')
    svg.text(40, 70, 'Edge-conditioned message passing with a hierarchical '
                     'mean + attention readout.', size=13.5, fill=MUTED)
    svg.line(40, 88, W - 40, 88, stroke=GRID, sw=1.5)

    # Input
    y = 112
    svg.rect(cx - 250, y, 500, 54, stroke=LINE, rx=10, sw=1.2)
    svg.text(cx, y + 22, 'Input: SMILES string', size=12.5, fill=MUTED, anchor='middle')
    svg.text(cx, y + 42, 'Cn1cnc2c1c(=O)n(C)c(=O)n2C', size=13.5, anchor='middle',
             family=MONO, weight='600')

    svg.arrow_down(cx, y + 54, y + 92, label='RDKit')

    # Featurisation: two side-by-side cards
    y = y + 92
    gap, cw = 28, 236
    lx, rx_ = cx - gap / 2 - cw, cx + gap / 2
    atom_rows = [
        ('Atomic symbol', 'one-hot', 44),
        ('Degree 0-10', 'one-hot', 12),
        ('Formal charge', 'scalar', 1),
        ('Num hydrogens 0-4', 'one-hot', 6),
        ('In ring', 'binary', 1),
        ('Is aromatic', 'binary', 1),
        ('Hybridisation', 'one-hot', 5),
        ('Chirality', 'one-hot', 3),
    ]
    bond_rows = [
        ('Bond type', 'one-hot', 4),
        ('Is conjugated', 'binary', 1),
        ('Is in ring', 'binary', 1),
        ('Stereo', 'one-hot', 4),
    ]
    ch = 44 + max(len(atom_rows), len(bond_rows)) * 21 + 34

    ty = card(svg, lx, y, cw, ch, 'Atom features  →  73-d')
    for name, kind, dim in atom_rows:
        svg.text(lx + 16, ty, name, size=11.5)
        svg.text(lx + cw - 46, ty, kind, size=10.5, fill=MUTED, anchor='end')
        svg.text(lx + cw - 16, ty, str(dim), size=11.5, anchor='end',
                 family=MONO, fill=MUTED)
        ty += 21
    svg.line(lx + 16, ty - 12, lx + cw - 16, ty - 12, stroke=GRID, sw=1)
    svg.text(lx + 16, ty + 8, 'per atom → node matrix x', size=11, fill=MUTED, style='italic')

    ty = card(svg, rx_, y, cw, ch, 'Bond features  →  10-d')
    for name, kind, dim in bond_rows:
        svg.text(rx_ + 16, ty, name, size=11.5)
        svg.text(rx_ + cw - 46, ty, kind, size=10.5, fill=MUTED, anchor='end')
        svg.text(rx_ + cw - 16, ty, str(dim), size=11.5, anchor='end',
                 family=MONO, fill=MUTED)
        ty += 21
    svg.line(rx_ + 16, ty - 12, rx_ + cw - 16, ty - 12, stroke=GRID, sw=1)
    svg.text(rx_ + 16, ty + 8, 'stored in both directions:', size=11, fill=MUTED,
             style='italic')
    svg.text(rx_ + 16, ty + 25, 'bond k → edges 2k, 2k+1', size=11, fill=MUTED, family=MONO)

    # Join arrows into the projection
    y = y + ch
    svg.path(f'M {lx + cw / 2:.1f} {y} L {lx + cw / 2:.1f} {y + 22} '
             f'L {cx:.1f} {y + 22}', stroke=MUTED, sw=1.6)
    svg.path(f'M {rx_ + cw / 2:.1f} {y} L {rx_ + cw / 2:.1f} {y + 22} '
             f'L {cx:.1f} {y + 22}', stroke=MUTED, sw=1.6)
    svg.arrow_down(cx, y + 22, y + 56)

    # Input projection
    y = y + 56
    svg.rect(cx - 250, y, 500, 44, stroke=LINE, rx=10, sw=1.2)
    svg.text(cx, y + 28, 'Input projection: Linear(73 to 128) + ReLU', size=13,
             anchor='middle', weight='600')
    svg.arrow_down(cx, y + 44, y + 82, label='[N, 128]')

    # Conv stack
    y = y + 82
    for idx, (title, formula, note, accent) in enumerate([
        ('Layer 1: EdgeConditionedConv',
         'msg(i,j) = MLP([ x_i ‖ x_j ‖ e_ij ])',
         'x_i ← LayerNorm( x_i + Linear( Σ_j msg(i,j) ) ),  then Dropout(0.1)', False),
        ('Layer 2: EdgeConditionedConv',
         'msg(i,j) = MLP([ x_i ‖ x_j ‖ e_ij ])',
         'Same form as layer 1. Bond features re-enter at every hop.', False),
        ('Layer 3: EdgeConditionedConv + attention gate',
         'α_ij = sigmoid( Linear([ x_i ‖ e_ij ]) )',
         'x_i ← LayerNorm( x_i + Linear( Σ_j α_ij · msg(i,j) ) )', True),
    ]):
        conv_h = 114 if accent else 92
        ty = card(svg, cx - 250, y, 500, conv_h, title, accent=accent)
        svg.rect(cx - 234, ty - 14, 468, 26, fill='#f1f5f9', rx=6)
        svg.text(cx - 226, ty + 4, formula, size=12, family=MONO, weight='500')
        svg.text(cx - 234, ty + 32, note, size=11.5, fill=MUTED)
        if accent:
            svg.text(cx - 234, ty + 54, 'α_ij is read back by get_edge_importance() '
                                        'for per-bond importance.', size=11, fill=ACCENT)
        y += conv_h
        svg.arrow_down(cx, y, y + 34, label='[N, 128]' if idx < 2 else None)
        y += 34

    # Readout
    rh = 128
    ty = card(svg, cx - 250, y, 500, rh, 'Hierarchical readout', accent=True)
    svg.text(cx - 234, ty, 'Two views of the same node set, concatenated:', size=11.5,
             fill=MUTED)
    bw = 222
    svg.rect(cx - 234, ty + 12, bw, 46, fill=PANEL, stroke=LINE, rx=8, sw=1.1)
    svg.text(cx - 234 + bw / 2, ty + 30, 'mean pool', size=12, anchor='middle', weight='600')
    svg.text(cx - 234 + bw / 2, ty + 47, '[B, 128]', size=11, anchor='middle',
             family=MONO, fill=MUTED)
    svg.rect(cx + 12, ty + 12, bw, 46, fill=PANEL, stroke=ACCENT, rx=8, sw=1.3)
    svg.text(cx + 12 + bw / 2, ty + 30, 'attention-weighted pool', size=12,
             anchor='middle', weight='600', fill=ACCENT)
    svg.text(cx + 12 + bw / 2, ty + 47, 'a_i = σ(x_i) / Σ σ(x_j)   [B, 128]',
             size=9.5, anchor='middle', family=MONO, fill=MUTED)
    svg.text(cx, ty + 76, 'concat  →  graph representation [B, 256]', size=12,
             anchor='middle', family=MONO, weight='600')
    y += rh
    svg.arrow_down(cx, y, y + 34, label='[B, 256]')
    y += 34

    # Head
    svg.rect(cx - 250, y, 500, 46, stroke=LINE, rx=10, sw=1.2)
    svg.text(cx, y + 29, 'Linear(256 → 128) → ReLU → Dropout(0.2) → Linear(128 → T)',
             size=12.5, anchor='middle', family=MONO)
    y += 46
    svg.arrow_down(cx, y, y + 34, label='[B, T]')
    y += 34

    # Loss
    lh = 76
    ty = card(svg, cx - 250, y, 500, lh, 'Loss: computed over measured labels only')
    svg.text(cx - 234, ty, 'MSE (regression)   |   BCEWithLogits (classification)',
             size=12, family=MONO)
    svg.text(cx - 234, ty + 20, 'Masked by DeepChem label weights: only entries with '
                                'w > 0 contribute.', size=11.5, fill=MUTED)

    return svg.save('architecture.svg')


# --- figure 2: system / data flow ---
def fig_system() -> Path:
    W, H = 940, 560
    svg = Svg(W, H)
    svg.text(40, 46, 'System overview', size=24, weight='700')
    svg.text(40, 70, 'How a SMILES string becomes a prediction, and how training '
                     'produces the numbers in the results table.', size=13.5, fill=MUTED)
    svg.line(40, 88, W - 40, 88, stroke=GRID, sw=1.5)

    # Serving path
    svg.text(40, 124, 'SERVING PATH', size=11, weight='700', fill=MUTED)
    boxes = [
        ('Browser', 'React + D3\nforce-directed graph', '#0ea5e9'),
        ('FastAPI', 'POST /predict\nvalidate · canonicalise', '#14b8a6'),
        ('RDKit', 'SMILES → graph\n73-d atoms, 10-d bonds', '#f59e0b'),
        ('GNN', 'checkpoint\n+ importance', ACCENT),
    ]
    bw, bh, gap = 196, 88, 32
    x = 40
    y = 138
    for i, (title, body, colour) in enumerate(boxes):
        svg.rect(x, y, bw, bh, fill=PANEL, stroke=colour, rx=10, sw=1.5)
        svg.rect(x, y, 4, bh, fill=colour, rx=2)
        svg.text(x + 18, y + 28, title, size=14, weight='650', fill=colour)
        for j, ln in enumerate(body.split('\n')):
            svg.text(x + 18, y + 50 + j * 17, ln, size=11.5, fill=MUTED)
        if i < len(boxes) - 1:
            ax = x + bw
            svg.line(ax + 6, y + bh / 2, ax + gap - 10, y + bh / 2, stroke=MUTED, sw=1.6)
            svg.path(f'M {ax + gap - 10.5:.1f} {y + bh / 2 - 4.5:.1f} '
                     f'L {ax + gap - 4:.1f} {y + bh / 2:.1f} '
                     f'L {ax + gap - 10.5:.1f} {y + bh / 2 + 4.5:.1f} Z',
                     fill=MUTED, stroke=MUTED)
        x += bw + gap

    # Return arrow
    ry = y + bh + 22
    svg.path(f'M {40 + bw * 3.5 + gap * 3:.1f} {y + bh} '
             f'L {40 + bw * 3.5 + gap * 3:.1f} {ry} L {40 + bw / 2:.1f} {ry} '
             f'L {40 + bw / 2:.1f} {y + bh + 6:.1f}', stroke=MUTED, sw=1.4, dash='5,4')
    svg.path(f'M {40 + bw / 2 - 4.5:.1f} {y + bh + 10:.1f} '
             f'L {40 + bw / 2:.1f} {y + bh + 3:.1f} '
             f'L {40 + bw / 2 + 4.5:.1f} {y + bh + 10:.1f} Z', fill=MUTED, stroke=MUTED)
    svg.text(40 + bw * 1.9, ry - 7, 'predictions · per-atom + per-bond importance · '
                                    'canonical SMILES', size=11, fill=MUTED)

    # Training path
    ty0 = 320
    svg.line(40, ty0 - 24, W - 40, ty0 - 24, stroke=GRID, sw=1.5)
    svg.text(40, ty0, 'TRAINING PATH', size=11, weight='700', fill=MUTED)
    tboxes = [
        ('DeepChem', 'MoleculeNet +\nscaffold split', '#0ea5e9'),
        ('Label weights', 'w > 0 marks a\nmeasured label', '#ef4444'),
        ('train_all.py', 'models × datasets\n× seeds', '#14b8a6'),
        ('experiments/runs', 'one JSON per run:\nconfig · curve · test', ACCENT),
    ]
    x, y = 40, ty0 + 14
    for i, (title, body, colour) in enumerate(tboxes):
        svg.rect(x, y, bw, bh, fill=PANEL, stroke=colour, rx=10, sw=1.5)
        svg.rect(x, y, 4, bh, fill=colour, rx=2)
        svg.text(x + 18, y + 28, title, size=14, weight='650', fill=colour)
        for j, ln in enumerate(body.split('\n')):
            svg.text(x + 18, y + 50 + j * 17, ln, size=11.5, fill=MUTED)
        if i < len(tboxes) - 1:
            ax = x + bw
            svg.line(ax + 6, y + bh / 2, ax + gap - 10, y + bh / 2, stroke=MUTED, sw=1.6)
            svg.path(f'M {ax + gap - 10.5:.1f} {y + bh / 2 - 4.5:.1f} '
                     f'L {ax + gap - 4:.1f} {y + bh / 2:.1f} '
                     f'L {ax + gap - 10.5:.1f} {y + bh / 2 + 4.5:.1f} Z',
                     fill=MUTED, stroke=MUTED)
        x += bw + gap

    fy = y + bh + 30
    svg.rect(40, fy, W - 80, 46, fill=ACCENT_SOFT, stroke=ACCENT, rx=10, sw=1.4)
    svg.text(58, fy + 28, 'aggregate_results.py  →  experiments/RESULTS.md  →  '
                          'docs/figures/*.svg', size=12.5, family=MONO, weight='600',
             fill=ACCENT)
    svg.text(W - 58, fy + 28, 'every figure regenerates from the logs', size=11,
             fill=MUTED, anchor='end')
    return svg.save('system.svg')


# --- figure 3: results per dataset ---
def fig_results(dataset: str, by_model: dict[str, list[dict]]) -> Path | None:
    present = [m for m in ORDER if m in by_model]
    if not present:
        return None

    name, metric_label, better = DATASET_META.get(dataset, (dataset.upper(), 'metric', 'higher'))

    stats = {}
    for m in present:
        vals = [r['test_metric'] for r in by_model[m]]
        stats[m] = (
            statistics.fmean(vals),
            statistics.stdev(vals) if len(vals) > 1 else 0.0,
            len(vals),
            sorted(vals),
        )

    W, H = 760, 470
    svg = Svg(W, H)
    svg.text(40, 44, f'{name}: test {metric_label}', size=20, weight='700')
    seed_counts = {s[2] for s in stats.values()}
    seed_note = (f'{seed_counts.pop()} seeds' if len(seed_counts) == 1
                 else 'seed count varies')
    svg.text(40, 66, f'Scaffold split · mean ± sample std over {seed_note} · '
                     f'{better} is better', size=12.5, fill=MUTED)

    # Plot frame
    px, py = 78, 100
    pw, ph = W - px - 40, 268

    lo = min(mean - sd for mean, sd, _, _ in stats.values())
    hi = max(mean + sd for mean, sd, _, _ in stats.values())
    if better == 'higher':
        axis_lo, axis_hi = max(0.0, min(0.5, lo - 0.08)), min(1.0, hi + 0.06)
    else:
        axis_lo, axis_hi = 0.0, hi + 0.12
    if axis_hi - axis_lo < 1e-6:
        axis_hi = axis_lo + 1.0

    ticks = nice_ticks(axis_lo, axis_hi)
    axis_lo, axis_hi = min(ticks[0], axis_lo), max(ticks[-1], axis_hi)

    def ypos(v: float) -> float:
        return py + ph - (v - axis_lo) / (axis_hi - axis_lo) * ph

    for t in ticks:
        gy = ypos(t)
        if gy < py - 1 or gy > py + ph + 1:
            continue
        svg.line(px, gy, px + pw, gy, stroke=GRID, sw=1)
        svg.text(px - 12, gy + 4, f'{t:g}', size=11, fill=MUTED, anchor='end',
                 family=MONO)
    svg.line(px, py, px, py + ph, stroke=LINE, sw=1.2)
    svg.line(px, py + ph, px + pw, py + ph, stroke=LINE, sw=1.2)

    n = len(present)
    slot = pw / n
    barw = min(84, slot * 0.52)
    for i, m in enumerate(present):
        mean, sd, k, vals = stats[m]
        cxb = px + slot * (i + 0.5)
        top = ypos(mean)
        base = py + ph
        colour = SERIES[m]
        svg.rect(cxb - barw / 2, top, barw, max(1.0, base - top), fill=colour,
                 rx=5, opacity=0.9 if m == 'proposed' else 0.72)

        # error bar
        if sd > 0:
            yl, yh = ypos(mean - sd), ypos(mean + sd)
            svg.line(cxb, yh, cxb, yl, stroke=INK, sw=1.4)
            svg.line(cxb - 9, yh, cxb + 9, yh, stroke=INK, sw=1.4)
            svg.line(cxb - 9, yl, cxb + 9, yl, stroke=INK, sw=1.4)

        # individual seeds, so the reader sees the actual spread
        for v in vals:
            svg.circle(cxb + barw / 2 + 13, ypos(v), 2.6, fill=INK)

        # Keep the value label clear of the error-bar cap.
        label_y = min(top, ypos(mean + sd)) - 10 if sd > 0 else top - 10
        svg.text(cxb, label_y, f'{mean:.3f}', size=13,
                 anchor='middle', weight='700', fill=INK)
        svg.text(cxb, base + 20, SHORT[m], size=12.5, anchor='middle', weight='650')
        svg.text(cxb, base + 36, f'n={k}', size=10.5, anchor='middle', fill=MUTED,
                 family=MONO)

    svg.text(40, py + ph + 72, 'Dots are individual seeds; the whisker is ±1 sample '
                               'standard deviation.', size=11.5, fill=MUTED)
    svg.text(40, py + ph + 90, 'All models share one scaffold split, one feature set '
                               'and one untuned hyperparameter setting.', size=11.5,
             fill=MUTED)
    return svg.save(f'results_{dataset}.svg')


# --- figure 4: validation curves ---
def fig_curves(dataset: str, by_model: dict[str, list[dict]]) -> Path | None:
    present = [m for m in ORDER if m in by_model and by_model[m][0].get('history')]
    if not present:
        return None

    name, metric_label, better = DATASET_META.get(dataset, (dataset.upper(), 'metric', 'higher'))

    W, H = 760, 440
    svg = Svg(W, H)
    svg.text(40, 44, f'{name}: validation {metric_label} per epoch', size=20, weight='700')
    svg.text(40, 66, 'One line per seed. Training stops after 20 epochs without '
                     'improvement; the best epoch is kept.', size=12.5, fill=MUTED)

    px, py = 78, 100
    pw, ph = W - px - 170, 262

    xs_max = max(len(r['history']) for m in present for r in by_model[m])
    vals = [h['val_metric'] for m in present for r in by_model[m]
            for h in r['history'] if not math.isnan(h['val_metric'])]
    if not vals:
        return None
    vlo, vhi = min(vals), max(vals)
    # Clip a wild first-epoch value so the useful range stays visible.
    p90 = sorted(vals)[int(len(vals) * 0.93)]
    if better == 'lower':
        vhi = min(vhi, p90 * 1.12)
    pad = (vhi - vlo) * 0.08 or 0.05
    vlo, vhi = vlo - pad, vhi + pad

    ticks = nice_ticks(vlo, vhi)
    for t in ticks:
        gy = py + ph - (t - vlo) / (vhi - vlo) * ph
        if gy < py - 1 or gy > py + ph + 1:
            continue
        svg.line(px, gy, px + pw, gy, stroke=GRID, sw=1)
        svg.text(px - 12, gy + 4, f'{t:g}', size=11, fill=MUTED, anchor='end', family=MONO)

    for e in range(0, xs_max + 1, max(10, (xs_max // 6 // 10) * 10 or 10)):
        gx = px + (e / max(1, xs_max - 1)) * pw
        if gx > px + pw:
            continue
        svg.line(gx, py, gx, py + ph, stroke=GRID, sw=1)
        svg.text(gx, py + ph + 20, str(e), size=11, fill=MUTED, anchor='middle', family=MONO)

    svg.line(px, py, px, py + ph, stroke=LINE, sw=1.2)
    svg.line(px, py + ph, px + pw, py + ph, stroke=LINE, sw=1.2)
    svg.text(px + pw / 2, py + ph + 44, 'epoch', size=12, fill=MUTED, anchor='middle')

    def pt(epoch, v):
        x = px + (epoch / max(1, xs_max - 1)) * pw
        y = py + ph - (min(max(v, vlo), vhi) - vlo) / (vhi - vlo) * ph
        return x, y

    for m in present:
        colour = SERIES[m]
        for r in by_model[m]:
            hist = [h for h in r['history'] if not math.isnan(h['val_metric'])]
            if not hist:
                continue
            d = ' '.join(
                ('M' if i == 0 else 'L') + f' {x:.1f} {y:.1f}'
                for i, (x, y) in enumerate(
                    pt(h['epoch'] - 1, h['val_metric']) for h in hist
                )
            )
            svg.path(d, stroke=colour, sw=1.9 if m == 'proposed' else 1.4,
                     fill='none')
            bx, by_ = pt(r['best_epoch'] - 1, r['best_val_metric'])
            svg.circle(bx, by_, 3.2, fill=PANEL, stroke=colour, sw=1.8)

    # Legend
    lx = px + pw + 26
    svg.text(lx, py + 2, 'MODEL', size=10.5, weight='700', fill=MUTED)
    for i, m in enumerate(present):
        yy = py + 22 + i * 30
        svg.line(lx, yy, lx + 20, yy, stroke=SERIES[m], sw=2.4)
        svg.text(lx + 27, yy + 4, SHORT[m], size=12, weight='600')
        best = min if better == 'lower' else max
        b = best(r['best_val_metric'] for r in by_model[m])
        svg.text(lx, yy + 19, f'best {b:.3f}', size=10.5, fill=MUTED, family=MONO)
    svg.circle(lx + 6, py + 22 + len(present) * 30 + 10, 3.2, fill=PANEL,
               stroke=MUTED, sw=1.8)
    svg.text(lx + 18, py + 22 + len(present) * 30 + 14, 'best epoch', size=10.5,
             fill=MUTED)
    return svg.save(f'curves_{dataset}.svg')


# --- figure 5: label masking ---
def fig_label_masking(runs: list[dict]) -> Path:
    """Why label weights matter: a small grid of measured vs unmeasured labels."""
    coverage = None
    for r in runs:
        if r['dataset'] == 'tox21':
            coverage = r.get('data', {}).get('label_coverage')
            break
    if not coverage:
        # No Tox21 run logged yet, so read coverage straight from the cache.
        try:
            import sys
            sys.path.insert(0, str(ROOT / 'backend'))
            from utils.dataset import MoleculeDataset
            ds = MoleculeDataset('tox21')
            ds.load_splits()
            coverage = ds.label_coverage or None
        except Exception:
            coverage = None

    W, H = 760, 452
    svg = Svg(W, H)
    svg.text(40, 44, 'Multi-task labels are sparse', size=20, weight='700')
    svg.text(40, 66, 'DeepChem stores an unmeasured assay as y = 0 with weight '
                     'w = 0. Only w > 0 enters the loss and the metric.',
             size=12.5, fill=MUTED)

    # Grid illustration
    gx, gy = 40, 108
    cols, rows = 12, 7
    cell, pad = 22, 4
    svg.text(gx, gy - 10, 'molecules × 12 Tox21 assays', size=11, fill=MUTED)
    # Deterministic pseudo-pattern standing in for real sparsity.
    seedv = 12345
    for r_ in range(rows):
        for c in range(cols):
            seedv = (1103515245 * seedv + 12345) % (2 ** 31)
            measured = (seedv % 100) >= 24   # ~24% unmeasured, as in the test split
            x = gx + c * (cell + pad)
            y = gy + r_ * (cell + pad)
            if measured:
                svg.rect(x, y, cell, cell, fill='#c7d2fe', stroke=ACCENT, rx=4, sw=1)
            else:
                svg.rect(x, y, cell, cell, fill='#eef1f5', stroke='#94a3b8', rx=4, sw=1)
                svg.line(x + 6, y + 6, x + cell - 6, y + cell - 6, stroke='#94a3b8', sw=1.4)
                svg.line(x + cell - 6, y + 6, x + 6, y + cell - 6, stroke='#94a3b8', sw=1.4)

    # Legend + consequence
    lx = gx + cols * (cell + pad) + 26
    svg.rect(lx, gy + 2, 16, 16, fill='#c7d2fe', stroke=ACCENT, rx=4, sw=1)
    svg.text(lx + 24, gy + 15, 'measured  (w = 1)', size=12)
    svg.rect(lx, gy + 30, 16, 16, fill='#eef1f5', stroke='#94a3b8', rx=4, sw=1)
    svg.line(lx + 4, gy + 34, lx + 12, gy + 42, stroke='#94a3b8', sw=1.4)
    svg.line(lx + 12, gy + 34, lx + 4, gy + 42, stroke='#94a3b8', sw=1.4)
    svg.text(lx + 24, gy + 43, 'unmeasured  (w = 0)', size=12)

    by = gy + rows * (cell + pad) + 26
    svg.rect(40, by, W - 80, 104, fill=ACCENT_SOFT, stroke=ACCENT, rx=10, sw=1.4)
    svg.text(58, by + 26, 'Measured label coverage, Tox21 scaffold split', size=12.5,
             weight='650', fill=ACCENT)
    if coverage:
        xx = 58
        for split in ('train', 'val', 'test'):
            if split not in coverage:
                continue
            pct = coverage[split] * 100
            svg.text(xx, by + 54, split, size=11.5, fill=MUTED)
            svg.text(xx, by + 76, f'{pct:.1f}%', size=19, weight='700', family=MONO)
            xx += 150
        svg.text(xx + 10, by + 54, 'of label slots carry a real measurement;', size=11.5,
                 fill=MUTED)
        svg.text(xx + 10, by + 74, 'the rest are excluded from loss and AUC.', size=11.5,
                 fill=MUTED)
    else:
        svg.text(58, by + 60, 'Run  python data/download_datasets.py --dataset tox21  '
                              'to measure coverage.', size=12, family=MONO, fill=MUTED)
    return svg.save('label_masking.svg')


# --- main ---
def main() -> None:
    written = [fig_architecture(), fig_system()]

    runs = load_runs()
    grouped = group_by_dataset(runs)
    for dataset in ['esol', 'bbbp', 'tox21', 'hiv']:
        if dataset not in grouped:
            continue
        for fn in (fig_results, fig_curves):
            p = fn(dataset, grouped[dataset])
            if p:
                written.append(p)

    written.append(fig_label_masking(runs))

    print(f'{len(runs)} run log(s) found.')
    for p in written:
        print(f'  wrote {p.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
