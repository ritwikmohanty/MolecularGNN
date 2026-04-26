export interface PredictionRequest {
  smiles: string;
  model: 'proposed' | 'gcn' | 'gat' | 'mpnn';
  dataset: 'esol' | 'bbbp' | 'tox21' | 'hiv';
}

export interface GraphNode {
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
}

export interface GraphEdge {
  source: number | GraphNode;
  target: number | GraphNode;
  bondType: 'single' | 'double' | 'triple' | 'aromatic';
  importance: number;
}

export interface MoleculeGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface Prediction {
  taskName: string;
  value: number;
  unit?: string;
  confidence?: number;
}

export interface PredictionResponse {
  predictions: Prediction[];
  graph: MoleculeGraph;
  molFormula: string;
  molWeight: number;
  canonicalSmiles: string;
  isMock?: boolean;
}

export interface ValidationResponse {
  valid: boolean;
  canonicalSmiles?: string;
  molFormula?: string;
  molWeight?: number;
  error?: string;
}

export interface ExampleMolecule {
  name: string;
  smiles: string;
  formula: string;
}

export interface ModelInfo {
  model: string;
  dataset: string;
  available: boolean;
}
