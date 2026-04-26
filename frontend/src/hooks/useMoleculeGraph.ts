import { useState, useEffect, useRef } from 'react';
import * as d3 from 'd3';
import type { MoleculeGraph, GraphNode } from '../types/molecule';

export type SimNode = GraphNode & d3.SimulationNodeDatum & { id: number };

export interface SimEdge extends d3.SimulationLinkDatum<SimNode> {
  bondType: 'single' | 'double' | 'triple' | 'aromatic';
  importance: number;
}

export const useMoleculeGraph = (
  graph: MoleculeGraph | null,
  width = 500,
  height = 400,
) => {
  const [nodes, setNodes] = useState<SimNode[]>([]);
  const [edges, setEdges] = useState<SimEdge[]>([]);
  const simulationRef = useRef<d3.Simulation<SimNode, SimEdge> | null>(null);

  useEffect(() => {
    if (simulationRef.current) {
      simulationRef.current.stop();
      simulationRef.current = null;
    }

    if (!graph || graph.nodes.length === 0) {
      setNodes([]);
      setEdges([]);
      return;
    }

    const simNodes: SimNode[] = graph.nodes.map((n) => ({
      ...n,
      x: width / 2 + (Math.random() - 0.5) * 80,
      y: height / 2 + (Math.random() - 0.5) * 80,
    }));

    const idMap = new Map(simNodes.map((n) => [n.id, n]));

    const simEdges: SimEdge[] = graph.edges.map((e) => ({
      source: typeof e.source === 'number' ? e.source : (e.source as GraphNode).id,
      target: typeof e.target === 'number' ? e.target : (e.target as GraphNode).id,
      bondType: e.bondType,
      importance: e.importance,
    }));

    const simulation = d3
      .forceSimulation<SimNode, SimEdge>(simNodes)
      .force(
        'link',
        d3
          .forceLink<SimNode, SimEdge>(simEdges)
          .id((d) => d.id)
          .distance(60),
      )
      .force('charge', d3.forceManyBody().strength(-220))
      .force('center', d3.forceCenter(width / 2, height / 2))
      .force('collide', d3.forceCollide<SimNode>(28));

    simulationRef.current = simulation;

    let rafId: number;
    const tick = () => {
      cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        setNodes([...simNodes]);
        setEdges([...simEdges]);
      });
    };

    simulation.on('tick', tick);
    simulation.on('end', tick);

    return () => {
      cancelAnimationFrame(rafId);
      simulation.stop();
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [graph]);

  return { nodes, edges, simulationRef };
};
