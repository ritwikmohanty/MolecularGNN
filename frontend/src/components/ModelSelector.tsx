import React from 'react';
import { clsx } from 'clsx';
import type { PredictionRequest } from '../types/molecule';

type Model = PredictionRequest['model'];
type Dataset = PredictionRequest['dataset'];

interface Props {
  model: Model;
  dataset: Dataset;
  onModelChange: (m: Model) => void;
  onDatasetChange: (d: Dataset) => void;
}

const MODELS: { value: Model; label: string; desc: string }[] = [
  { value: 'proposed', label: 'EdgeAware GNN', desc: 'Novel edge-conditioned + hierarchical readout' },
  { value: 'gcn', label: 'GCN', desc: 'Graph Convolutional Network baseline' },
  { value: 'gat', label: 'GAT', desc: 'Graph Attention Network baseline' },
  { value: 'mpnn', label: 'MPNN', desc: 'Message Passing Neural Network baseline' },
];

const DATASETS: { value: Dataset; label: string; task: string; type: string }[] = [
  { value: 'esol', label: 'ESOL', task: 'Solubility', type: 'Regression' },
  { value: 'bbbp', label: 'BBBP', task: 'BBB Permeability', type: 'Classification' },
  { value: 'tox21', label: 'Tox21', task: 'Toxicity (12 targets)', type: 'Multi-task' },
  { value: 'hiv', label: 'HIV', task: 'HIV Inhibition', type: 'Classification' },
];

export const ModelSelector: React.FC<Props> = ({
  model, dataset, onModelChange, onDatasetChange,
}) => {
  return (
    <div className="space-y-4">
      <div>
        <label className="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">
          Model Architecture
        </label>
        <div className="grid grid-cols-2 gap-2">
          {MODELS.map((m) => (
            <button
              key={m.value}
              onClick={() => onModelChange(m.value)}
              className={clsx(
                'text-left px-3 py-2.5 rounded-lg border text-sm transition',
                model === m.value
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400 hover:border-slate-500 hover:text-slate-300',
              )}
            >
              <div className="font-medium">{m.label}</div>
              <div className="text-xs opacity-70 mt-0.5 leading-tight">{m.desc}</div>
            </button>
          ))}
        </div>
      </div>

      <div>
        <label className="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">
          Dataset / Task
        </label>
        <div className="grid grid-cols-2 gap-2">
          {DATASETS.map((d) => (
            <button
              key={d.value}
              onClick={() => onDatasetChange(d.value)}
              className={clsx(
                'text-left px-3 py-2.5 rounded-lg border text-sm transition',
                dataset === d.value
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-300'
                  : 'bg-slate-900 border-slate-700 text-slate-400 hover:border-slate-500 hover:text-slate-300',
              )}
            >
              <div className="font-medium">{d.label}</div>
              <div className="text-xs opacity-70 mt-0.5">{d.task}</div>
              <div className="text-xs opacity-50">{d.type}</div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
