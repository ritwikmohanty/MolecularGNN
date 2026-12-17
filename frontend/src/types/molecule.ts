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
 /** Total hydrogens on the atom (implicit + explicit). Older API builds omit it. */
 numHs?: number;
 importance: number;
 /** RDKit 2D depiction coordinates. Absent on older API builds. */
 x?: number;
 y?: number;
}

export interface GraphEdge {
 source: number;
 target: number;
 bondType: 'single' | 'double' | 'triple' | 'aromatic';
 /** Kekule bond order (1-3), for drawing aromatic rings. Display only; absent on older API builds. */
 order?: number;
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
 confidence?: number | null;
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
