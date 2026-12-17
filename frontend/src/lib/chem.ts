import { extent, mean, median } from 'd3-array';
import { lab } from 'd3-color';
import { forceCollide, forceLink, forceManyBody, forceSimulation, type SimulationLinkDatum, type SimulationNodeDatum } from 'd3-force';
import { interpolateLab } from 'd3-interpolate';
import type { GraphNode, MoleculeGraph } from '../types/molecule';

/* ------------------------------------------------------------------ colour */

/** CPK convention, re-tuned to sit on a white plate at readable contrast. */
const ELEMENT_COLORS: Record<string, string> = {
  C: '#2a2d31',
  N: '#2d5bd3',
  O: '#d0402f',
  S: '#c99a06',
  F: '#3f9b57',
  Cl: '#2e8b57',
  Br: '#8b3a1a',
  I: '#6e4a9e',
  P: '#dd7a1a',
  B: '#d28a6a',
  Si: '#8a7a5a',
};

export const ELEMENT_NAMES: Record<string, string> = {
  C: 'Carbon', N: 'Nitrogen', O: 'Oxygen', S: 'Sulfur', F: 'Fluorine', Cl: 'Chlorine',
  Br: 'Bromine', I: 'Iodine', P: 'Phosphorus', B: 'Boron', Si: 'Silicon', H: 'Hydrogen',
};

export const elementColor = (el: string) => ELEMENT_COLORS[el] ?? '#7c8087';

/** Single-hue sequential ramp, pale to deep, for atom importance in [0, 1]. */
const importanceRamp = interpolateLab('#f4e6dc', '#9e2a19');
export const importanceColor = (t: number) => importanceRamp(Math.max(0, Math.min(1, t)));
export const IMPORTANCE_STOPS = [0, 0.25, 0.5, 0.75, 1].map(importanceColor);

/** Ink or paper text, whichever reads on the given fill. */
export function textOn(fill: string): string {
  const c = lab(fill);
  return c.l > 62 ? '#1b1d20' : '#ffffff';
}

/* ------------------------------------------------------------------ layout */

export interface PlacedAtom {
  node: GraphNode;
  x: number;
  y: number;
  r: number;
  labelled: boolean;
}

export interface BondLine {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  dashed?: boolean;
}

export interface PlacedBond {
  key: string;
  source: number;
  target: number;
  bondType: string;
  importance: number;
  lines: BondLine[];
}

export interface Layout {
  atoms: PlacedAtom[];
  bonds: PlacedBond[];
  bondLength: number;
}

interface Options {
  width: number;
  height: number;
  padding?: number;
  maxBond?: number;
}

/** Raw 2D positions: RDKit depiction if the API sent it, otherwise a settled force layout. */
function rawPositions(graph: MoleculeGraph): Array<[number, number]> {
  const hasCoords = graph.nodes.length > 0 && graph.nodes.every((n) => typeof n.x === 'number' && typeof n.y === 'number');
  if (hasCoords) {
    // RDKit's y axis points up; SVG's points down.
    return graph.nodes.map((n) => [n.x as number, -(n.y as number)]);
  }

  type Sim = SimulationNodeDatum & { id: number };
  const nodes: Sim[] = graph.nodes.map((n, i) => ({
    id: n.id,
    x: Math.cos(i * 2.4) * (i + 1) * 0.3,
    y: Math.sin(i * 2.4) * (i + 1) * 0.3,
  }));
  const links = graph.edges.map((e) => ({ source: e.source, target: e.target }));
  const sim = forceSimulation(nodes)
    .force('link', forceLink<Sim, SimulationLinkDatum<Sim>>(links).id((d) => d.id).distance(1).strength(1))
    .force('charge', forceManyBody().strength(-0.9))
    .force('collide', forceCollide(0.55))
    .stop();
  for (let i = 0; i < 400; i++) sim.tick();
  return nodes.map((n) => [n.x ?? 0, n.y ?? 0]);
}

/** Centroid of the smallest ring through bond a-b, used to draw the inner line on the correct side. */
function ringCentre(
  a: number,
  b: number,
  adj: Map<number, number[]>,
  pos: Map<number, [number, number]>,
): [number, number] | null {
  // Shortest path a -> b that does not use the a-b bond itself.
  const prev = new Map<number, number>([[a, -1]]);
  const queue = [a];
  while (queue.length) {
    const cur = queue.shift() as number;
    if (cur === b) break;
    for (const nb of adj.get(cur) ?? []) {
      if (cur === a && nb === b) continue;
      if (!prev.has(nb)) {
        prev.set(nb, cur);
        queue.push(nb);
      }
    }
  }
  if (!prev.has(b)) return null;
  const ring: number[] = [];
  for (let c = b; c !== -1; c = prev.get(c) as number) ring.push(c);
  if (ring.length > 8) return null;
  const pts = ring.map((id) => pos.get(id) as [number, number]);
  return [mean(pts, (p) => p[0]) as number, mean(pts, (p) => p[1]) as number];
}

export function layoutMolecule(graph: MoleculeGraph, opts: Options): Layout {
  const { width, height, padding = 36, maxBond = 54 } = opts;
  if (!graph.nodes.length) return { atoms: [], bonds: [], bondLength: maxBond };

  const raw = rawPositions(graph);
  const index = new Map(graph.nodes.map((n, i) => [n.id, i]));

  const lengths = graph.edges.map((e) => {
    const p = raw[index.get(e.source) as number];
    const q = raw[index.get(e.target) as number];
    return Math.hypot(p[0] - q[0], p[1] - q[1]);
  });
  const rawBond = median(lengths) || 1;

  const [minX, maxX] = extent(raw, (p) => p[0]) as [number, number];
  const [minY, maxY] = extent(raw, (p) => p[1]) as [number, number];
  const spanX = Math.max(maxX - minX, rawBond);
  const spanY = Math.max(maxY - minY, rawBond);
  const scale = Math.min((width - 2 * padding) / spanX, (height - 2 * padding) / spanY, maxBond / rawBond);
  const bondLength = rawBond * scale;
  const ox = width / 2 - ((minX + maxX) / 2) * scale;
  const oy = height / 2 - ((minY + maxY) / 2) * scale;

  const pos = new Map<number, [number, number]>();
  graph.nodes.forEach((n, i) => pos.set(n.id, [raw[i][0] * scale + ox, raw[i][1] * scale + oy]));

  const heteroR = Math.max(9, Math.min(13, bondLength * 0.3));
  const carbonR = Math.max(4.5, Math.min(6.5, bondLength * 0.13));

  const atoms: PlacedAtom[] = graph.nodes.map((n) => {
    const [x, y] = pos.get(n.id) as [number, number];
    const labelled = n.element !== 'C' || n.formalCharge !== 0;
    return { node: n, x, y, r: labelled ? heteroR : carbonR, labelled };
  });

  const adj = new Map<number, number[]>();
  graph.edges.forEach((e) => {
    adj.set(e.source, [...(adj.get(e.source) ?? []), e.target]);
    adj.set(e.target, [...(adj.get(e.target) ?? []), e.source]);
  });
  const nodeById = new Map(graph.nodes.map((n) => [n.id, n]));

  const gap = Math.max(3.5, bondLength * 0.11);
  const bonds: PlacedBond[] = graph.edges.map((e, k) => {
    const [x1, y1] = pos.get(e.source) as [number, number];
    const [x2, y2] = pos.get(e.target) as [number, number];
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const main: BondLine = { x1, y1, x2, y2 };
    const offset = (d: number, trim = 0, dashed = false): BondLine => ({
      x1: x1 + nx * d + (dx / len) * trim,
      y1: y1 + ny * d + (dy / len) * trim,
      x2: x2 + nx * d - (dx / len) * trim,
      y2: y2 + ny * d - (dy / len) * trim,
      dashed,
    });

    const inRing = nodeById.get(e.source)?.isInRing && nodeById.get(e.target)?.isInRing;
    let lines: BondLine[] = [main];

    // Prefer the Kekule order the API sends; fall back to a dashed inner line for aromatic bonds.
    const order = e.order ?? (e.bondType === 'triple' ? 3 : e.bondType === 'double' ? 2 : 1);
    const dashedAromatic = e.order == null && e.bondType === 'aromatic';

    if (order === 3) {
      lines = [main, offset(gap), offset(-gap)];
    } else if (order === 2 || dashedAromatic) {
      const centre = inRing ? ringCentre(e.source, e.target, adj, pos) : null;
      if (centre) {
        const side = Math.sign(nx * (centre[0] - (x1 + x2) / 2) + ny * (centre[1] - (y1 + y2) / 2)) || 1;
        lines = [main, offset(side * gap * 1.3, len * 0.15, dashedAromatic)];
      } else if (order === 2) {
        lines = [offset(gap / 2 + 0.6), offset(-gap / 2 - 0.6)];
      }
    }

    return {
      key: `${e.source}-${e.target}-${k}`,
      source: e.source,
      target: e.target,
      bondType: e.bondType,
      importance: e.importance,
      lines,
    };
  });

  return { atoms, bonds, bondLength };
}

/** Hop distance from `focus` to every atom (breadth-first over bonds). */
export function hopDistances(graph: MoleculeGraph, focus: number): Map<number, number> {
  const adj = new Map<number, number[]>();
  graph.edges.forEach((e) => {
    adj.set(e.source, [...(adj.get(e.source) ?? []), e.target]);
    adj.set(e.target, [...(adj.get(e.target) ?? []), e.source]);
  });
  const dist = new Map<number, number>([[focus, 0]]);
  const queue = [focus];
  while (queue.length) {
    const cur = queue.shift() as number;
    for (const nb of adj.get(cur) ?? []) {
      if (!dist.has(nb)) {
        dist.set(nb, (dist.get(cur) as number) + 1);
        queue.push(nb);
      }
    }
  }
  return dist;
}

/** "C8H10N4O2" with real subscripts. */
export function prettyFormula(formula: string): string {
  const sub = '₀₁₂₃₄₅₆₇₈₉';
  return formula.replace(/\d/g, (d) => sub[Number(d)]);
}
