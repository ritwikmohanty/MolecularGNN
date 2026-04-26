import React, { useEffect, useRef, useState } from 'react';
import * as d3 from 'd3';
import type { MoleculeGraph } from '../types/molecule';

interface Props {
  graph: MoleculeGraph;
  highlightMode: 'element' | 'importance';
  width?: number;
  height?: number;
}

const ELEMENT_COLORS: Record<string, string> = {
  C: '#6b7280',
  N: '#3b82f6',
  O: '#ef4444',
  S: '#eab308',
  F: '#22c55e',
  Cl: '#16a34a',
  Br: '#92400e',
  I: '#7c3aed',
  P: '#f97316',
  Si: '#94a3b8',
  H: '#cbd5e1',
};

function elementColor(el: string): string {
  return ELEMENT_COLORS[el] ?? '#94a3b8';
}

function importanceColor(importance: number): string {
  const t = Math.max(0, Math.min(1, importance));
  if (t < 0.33) return `rgb(${Math.round(59 + t * 3 * 197)},${Math.round(130 - t * 3 * 80)},${Math.round(246 - t * 3 * 246)})`;
  if (t < 0.66) {
    const s = (t - 0.33) * 3;
    return `rgb(${Math.round(256)},${Math.round(50 + s * 120)},${Math.round(0)})`;
  }
  return `rgb(239,${Math.round(68 - (t - 0.66) * 3 * 40)},68)`;
}

interface TooltipState {
  x: number;
  y: number;
  element: string;
  charge: number;
  ring: boolean;
  aromatic: boolean;
  importance: number;
}

type SimNode = {
  id: number;
  element: string;
  atomicNumber: number;
  isAromatic: boolean;
  isInRing: boolean;
  formalCharge: number;
  importance: number;
  x?: number;
  y?: number;
  fx?: number | null;
  fy?: number | null;
} & d3.SimulationNodeDatum;

type SimEdge = {
  source: SimNode | number;
  target: SimNode | number;
  bondType: string;
  importance: number;
} & d3.SimulationLinkDatum<SimNode>;

export const MoleculeGraphView: React.FC<Props> = ({
  graph,
  highlightMode,
  width = 500,
  height = 400,
}) => {
  const svgRef = useRef<SVGSVGElement>(null);
  const simRef = useRef<d3.Simulation<SimNode, SimEdge> | null>(null);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);

  useEffect(() => {
    if (!svgRef.current) return;

    const svg = d3.select(svgRef.current);
    svg.selectAll('*').remove();

    if (!graph || graph.nodes.length === 0) return;

    // Clone for D3 mutation
    const nodes: SimNode[] = graph.nodes.map((n) => ({
      ...n,
      x: width / 2 + (Math.random() - 0.5) * 100,
      y: height / 2 + (Math.random() - 0.5) * 100,
    }));

    const edges: SimEdge[] = graph.edges.map((e) => ({
      source: typeof e.source === 'number' ? e.source : (e.source as { id: number }).id,
      target: typeof e.target === 'number' ? e.target : (e.target as { id: number }).id,
      bondType: e.bondType,
      importance: e.importance,
    }));

    const linkGroup = svg.append('g').attr('class', 'links');
    const nodeGroup = svg.append('g').attr('class', 'nodes');

    // Create bond groups (one group per edge, may contain multiple lines)
    const bondGroups = linkGroup
      .selectAll<SVGGElement, SimEdge>('g.bond')
      .data(edges)
      .join('g')
      .attr('class', 'bond');

    bondGroups.each(function (d) {
      const g = d3.select(this);
      const bt = d.bondType;
      const strokeOpacity = 0.4 + d.importance * 0.6;

      const baseAttrs = (line: d3.Selection<SVGLineElement, unknown, SVGGElement, unknown>) =>
        line
          .attr('stroke', '#475569')
          .attr('stroke-opacity', strokeOpacity)
          .attr('stroke-linecap', 'round');

      if (bt === 'aromatic') {
        baseAttrs(g.append('line'))
          .attr('stroke-width', 2)
          .attr('stroke-dasharray', '4,3');
      } else if (bt === 'double') {
        baseAttrs(g.append('line')).attr('stroke-width', 1.5);
        baseAttrs(g.append('line')).attr('stroke-width', 1.5);
      } else if (bt === 'triple') {
        baseAttrs(g.append('line')).attr('stroke-width', 1.5);
        baseAttrs(g.append('line')).attr('stroke-width', 1.5);
        baseAttrs(g.append('line')).attr('stroke-width', 1.5);
      } else {
        baseAttrs(g.append('line')).attr('stroke-width', 2);
      }
    });

    // Create atom nodes
    const atomNodes = nodeGroup
      .selectAll<SVGGElement, SimNode>('g.atom')
      .data(nodes, (d) => d.id)
      .join('g')
      .attr('class', 'atom')
      .style('cursor', 'grab');

    atomNodes.append('circle').attr('r', 17);
    atomNodes
      .append('text')
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'central')
      .attr('font-size', '11px')
      .attr('font-weight', '700')
      .attr('fill', 'white')
      .attr('pointer-events', 'none')
      .text((d) => d.element);

    // Apply colors
    applyColors(atomNodes, bondGroups, nodes, edges, highlightMode);

    // Tooltip hover
    atomNodes
      .on('mouseenter', function (event, d) {
        const rect = svgRef.current!.getBoundingClientRect();
        setTooltip({
          x: event.clientX - rect.left,
          y: event.clientY - rect.top,
          element: d.element,
          charge: d.formalCharge,
          ring: d.isInRing,
          aromatic: d.isAromatic,
          importance: d.importance,
        });
      })
      .on('mousemove', function (event) {
        const rect = svgRef.current!.getBoundingClientRect();
        setTooltip((prev) => prev ? { ...prev, x: event.clientX - rect.left, y: event.clientY - rect.top } : null);
      })
      .on('mouseleave', () => setTooltip(null));

    // Force simulation
    if (simRef.current) simRef.current.stop();

    const simulation = d3
      .forceSimulation<SimNode, SimEdge>(nodes)
      .force('link', d3.forceLink<SimNode, SimEdge>(edges).id((d) => d.id).distance(62))
      .force('charge', d3.forceManyBody().strength(-220))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('collide', d3.forceCollide<SimNode>(28));

    simRef.current = simulation;

    simulation.on('tick', () => {
      bondGroups.each(function (d) {
        const src = d.source as SimNode;
        const tgt = d.target as SimNode;
        const x1 = src.x ?? 0, y1 = src.y ?? 0;
        const x2 = tgt.x ?? 0, y2 = tgt.y ?? 0;
        const dx = x2 - x1, dy = y2 - y1;
        const len = Math.sqrt(dx * dx + dy * dy) || 1;
        const px = (-dy / len) * 3.5;
        const py = (dx / len) * 3.5;
        const g = d3.select(this);
        const bt = d.bondType;

        if (bt === 'single' || bt === 'aromatic') {
          g.select('line')
            .attr('x1', x1).attr('y1', y1)
            .attr('x2', x2).attr('y2', y2);
        } else if (bt === 'double') {
          g.selectAll<SVGLineElement, unknown>('line').each(function (_, i) {
            const dir = i === 0 ? -1 : 1;
            d3.select(this)
              .attr('x1', x1 + dir * px).attr('y1', y1 + dir * py)
              .attr('x2', x2 + dir * px).attr('y2', y2 + dir * py);
          });
        } else if (bt === 'triple') {
          g.selectAll<SVGLineElement, unknown>('line').each(function (_, i) {
            const dir = i === 0 ? -1 : i === 2 ? 1 : 0;
            d3.select(this)
              .attr('x1', x1 + dir * px).attr('y1', y1 + dir * py)
              .attr('x2', x2 + dir * px).attr('y2', y2 + dir * py);
          });
        }
      });

      atomNodes.attr('transform', (d) => `translate(${d.x ?? 0},${d.y ?? 0})`);
    });

    // Drag
    const drag = d3.drag<SVGGElement, SimNode>()
      .on('start', (event, d) => {
        if (!event.active) simulation.alphaTarget(0.3).restart();
        d.fx = d.x;
        d.fy = d.y;
        d3.select(event.sourceEvent.target.parentNode).style('cursor', 'grabbing');
      })
      .on('drag', (event, d) => {
        d.fx = event.x;
        d.fy = event.y;
      })
      .on('end', (event, d) => {
        if (!event.active) simulation.alphaTarget(0);
        d.fx = null;
        d.fy = null;
        d3.select(event.sourceEvent.target.parentNode).style('cursor', 'grab');
      });

    atomNodes.call(drag);

    return () => {
      simulation.stop();
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph]);

  // Re-apply colors when highlight mode changes without rebuilding simulation
  useEffect(() => {
    if (!svgRef.current) return;
    const svg = d3.select(svgRef.current);
    const atomNodes = svg.selectAll<SVGGElement, SimNode>('g.atom');
    const bondGroups = svg.selectAll<SVGGElement, SimEdge>('g.bond');
    if (atomNodes.empty()) return;
    applyColors(atomNodes, bondGroups, [], [], highlightMode);
  }, [highlightMode]);

  return (
    <div className="relative bg-slate-950 rounded-xl border border-slate-800 overflow-hidden">
      <svg
        ref={svgRef}
        width={width}
        height={height}
        className="w-full"
        style={{ maxHeight: height }}
      />
      {tooltip && (
        <div
          className="absolute pointer-events-none bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-200 shadow-xl z-10"
          style={{ left: tooltip.x + 12, top: tooltip.y - 8 }}
        >
          <div className="font-bold text-sm">{tooltip.element}</div>
          <div className="text-slate-400 space-y-0.5 mt-1">
            <div>Charge: {tooltip.charge > 0 ? `+${tooltip.charge}` : tooltip.charge}</div>
            <div>In ring: {tooltip.ring ? 'yes' : 'no'}</div>
            <div>Aromatic: {tooltip.aromatic ? 'yes' : 'no'}</div>
            <div>Importance: {tooltip.importance.toFixed(3)}</div>
          </div>
        </div>
      )}
      {(!graph || graph.nodes.length === 0) && (
        <div className="absolute inset-0 flex items-center justify-center text-slate-600 text-sm">
          Enter a SMILES string and click Predict to visualize
        </div>
      )}
    </div>
  );
};

function applyColors(
  atomNodes: d3.Selection<SVGGElement, SimNode, SVGGElement, unknown> | d3.Selection<SVGGElement, SimNode, d3.BaseType, unknown>,
  bondGroups: d3.Selection<SVGGElement, SimEdge, SVGGElement, unknown> | d3.Selection<SVGGElement, SimEdge, d3.BaseType, unknown>,
  _nodes: SimNode[],
  _edges: SimEdge[],
  mode: 'element' | 'importance',
) {
  atomNodes.select('circle').attr('fill', (d) =>
    mode === 'element' ? elementColor(d.element) : importanceColor(d.importance),
  );

  atomNodes
    .select('circle')
    .attr('stroke', (d) =>
      mode === 'importance' ? 'rgba(255,255,255,0.15)' : 'rgba(255,255,255,0.2)',
    )
    .attr('stroke-width', (d) =>
      mode === 'importance' ? 1 + d.importance * 3 : 1.5,
    );
}
