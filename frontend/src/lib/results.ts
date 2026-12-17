// Benchmark numbers are generated, never typed here.
// backend/aggregate_results.py reads backend/experiments/runs/*.json and writes
// src/data/results.json, so this site and the README always show the same values.
import resultsData from '../data/results.json';

export type Cell = { mean: number; std: number; n: number };

export interface ResultDataset {
  key: string;
  label: string;
  metric: string;
  better: 'lower' | 'higher';
}

export interface ResultRow {
  model: string;
  label: string;
  isOurs: boolean;
  cells: Record<string, Cell>;
}

export const GENERATED = resultsData.generated as string;
export const DATASETS = resultsData.datasets as ResultDataset[];
export const ROWS = resultsData.rows as ResultRow[];

/** Graph-only rows: one per architecture. */
export const BASE_ROWS = ROWS.filter((r) => !r.model.endsWith('-desc'));
export const descriptorRow = (model: string) => ROWS.find((r) => r.model === `${model}-desc`);

const SHORT: Record<string, string> = {
  gcn: 'GCN',
  gat: 'GAT',
  mpnn: 'MPNN',
  proposed: 'EdgeAware (ours)',
};
export const shortLabel = (model: string) => SHORT[model.replace(/-desc$/, '')] ?? model;

export function bestMean(key: string, rows: ResultRow[] = BASE_ROWS): number | null {
  const ds = DATASETS.find((d) => d.key === key);
  const vals = rows.map((r) => r.cells[key]?.mean).filter((v): v is number => typeof v === 'number');
  if (!ds || !vals.length) return null;
  return ds.better === 'lower' ? Math.min(...vals) : Math.max(...vals);
}

export const leads = (cell: Cell | undefined, key: string, rows?: ResultRow[]) => {
  const best = bestMean(key, rows);
  return cell != null && best != null && Math.abs(cell.mean - best) < 1e-9;
};

/** "1.052 ± 0.016", or "1.079 (1 seed)" when there is no spread to report. */
export function formatCell(cell: Cell | undefined): string {
  if (!cell) return 'n/a';
  if (cell.n < 2) return `${cell.mean.toFixed(3)} (1 seed)`;
  return `${cell.mean.toFixed(3)} ± ${cell.std.toFixed(3)}`;
}

/** Spread of ESOL improvement from adding descriptors, across models. */
export function descriptorGain(): { min: number; max: number } | null {
  const gains = BASE_ROWS.flatMap((r) => {
    const base = r.cells.esol?.mean;
    const desc = descriptorRow(r.model)?.cells.esol?.mean;
    return base != null && desc != null ? [base - desc] : [];
  });
  if (!gains.length) return null;
  return { min: Math.min(...gains), max: Math.max(...gains) };
}

export const generatedDate = () =>
  new Date(GENERATED).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric' });
