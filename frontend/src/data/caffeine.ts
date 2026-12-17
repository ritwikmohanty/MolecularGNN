import type { MoleculeGraph } from '../types/molecule';

/**
 * Caffeine, as the API returns it: canonical atom order and RDKit 2D depiction
 * coordinates. Inlined so the landing page can draw it without a backend.
 * Regenerate with backend/api.py's build_graph_json if the graph format changes.
 */
const nodes = [
  {"x": 2.145, "y": -0.662, "id": 0, "element": "C", "atomicNumber": 6, "isAromatic": false, "isInRing": false, "formalCharge": 0, "numHs": 3},
  {"x": 1.233, "y": -0.251, "id": 1, "element": "N", "atomicNumber": 7, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": 0.422, "y": -0.836, "id": 2, "element": "C", "atomicNumber": 6, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": 0.523, "y": -1.831, "id": 3, "element": "O", "atomicNumber": 8, "isAromatic": false, "isInRing": false, "formalCharge": 0, "numHs": 0},
  {"x": -0.49, "y": -0.426, "id": 4, "element": "C", "atomicNumber": 6, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": -0.591, "y": 0.569, "id": 5, "element": "C", "atomicNumber": 6, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": -1.568, "y": 0.781, "id": 6, "element": "N", "atomicNumber": 7, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": -2.071, "y": -0.083, "id": 7, "element": "C", "atomicNumber": 6, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 1},
  {"x": -1.405, "y": -0.829, "id": 8, "element": "N", "atomicNumber": 7, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": -1.617, "y": -1.806, "id": 9, "element": "C", "atomicNumber": 6, "isAromatic": false, "isInRing": false, "formalCharge": 0, "numHs": 3},
  {"x": 0.221, "y": 1.154, "id": 10, "element": "N", "atomicNumber": 7, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": 0.12, "y": 2.149, "id": 11, "element": "C", "atomicNumber": 6, "isAromatic": false, "isInRing": false, "formalCharge": 0, "numHs": 3},
  {"x": 1.133, "y": 0.743, "id": 12, "element": "C", "atomicNumber": 6, "isAromatic": true, "isInRing": true, "formalCharge": 0, "numHs": 0},
  {"x": 1.944, "y": 1.328, "id": 13, "element": "O", "atomicNumber": 8, "isAromatic": false, "isInRing": false, "formalCharge": 0, "numHs": 0},
];

const edges = [
  {"source": 0, "target": 1, "bondType": "single", "order": 1},
  {"source": 1, "target": 2, "bondType": "aromatic", "order": 1},
  {"source": 2, "target": 3, "bondType": "double", "order": 2},
  {"source": 2, "target": 4, "bondType": "aromatic", "order": 1},
  {"source": 4, "target": 5, "bondType": "aromatic", "order": 2},
  {"source": 5, "target": 6, "bondType": "aromatic", "order": 1},
  {"source": 6, "target": 7, "bondType": "aromatic", "order": 2},
  {"source": 7, "target": 8, "bondType": "aromatic", "order": 1},
  {"source": 8, "target": 9, "bondType": "single", "order": 1},
  {"source": 5, "target": 10, "bondType": "aromatic", "order": 1},
  {"source": 10, "target": 11, "bondType": "single", "order": 1},
  {"source": 10, "target": 12, "bondType": "aromatic", "order": 1},
  {"source": 12, "target": 13, "bondType": "double", "order": 2},
  {"source": 12, "target": 1, "bondType": "aromatic", "order": 1},
  {"source": 8, "target": 4, "bondType": "aromatic", "order": 1},
];

export const CAFFEINE: MoleculeGraph = {
  nodes: nodes.map((n) => ({ ...n, importance: 0 })),
  edges: edges.map((e) => ({ ...e, bondType: e.bondType as 'single' | 'double' | 'aromatic', importance: 0 })),
};

export const CAFFEINE_SMILES = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C';
