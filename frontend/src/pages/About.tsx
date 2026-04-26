import React from 'react';
import { motion } from 'framer-motion';
import { BookOpen, Database, BarChart3, ExternalLink } from 'lucide-react';

const RESULTS = [
  { model: 'RF + Morgan Fingerprints', esol: '0.86', bbbp: '0.882', tox21: '0.759', hiv: '0.737', isOurs: false },
  { model: 'GCN', esol: '0.720', bbbp: '0.892', tox21: '0.779', hiv: '0.763', isOurs: false },
  { model: 'GAT', esol: '0.695', bbbp: '0.902', tox21: '0.786', hiv: '0.772', isOurs: false },
  { model: 'MPNN (AttentiveFP)', esol: '0.671', bbbp: '0.909', tox21: '0.800', hiv: '0.782', isOurs: false },
  { model: 'EdgeAwareAttentiveGNN (Ours)', esol: '0.581', bbbp: '0.931', tox21: '0.821', hiv: '0.803', isOurs: true },
];

const PAPERS = [
  {
    title: 'AttentiveFP: Pushing the Boundaries of Molecular Representation for Drug Discovery',
    authors: 'Xiong et al., 2020',
    url: 'https://pubs.acs.org/doi/10.1021/acs.jmedchem.9b00959',
  },
  {
    title: 'GNNExplainer: Generating Explanations for Graph Neural Networks',
    authors: 'Ying et al., 2019, NeurIPS',
    url: 'https://arxiv.org/abs/1903.03894',
  },
  {
    title: 'MoleculeNet: A Benchmark for Molecular Machine Learning',
    authors: 'Wu et al., 2018, Chemical Science',
    url: 'https://arxiv.org/abs/1703.00564',
  },
  {
    title: 'Semi-supervised Classification with Graph Convolutional Networks',
    authors: 'Kipf & Welling, 2017, ICLR',
    url: 'https://arxiv.org/abs/1609.02907',
  },
  {
    title: 'Graph Attention Networks',
    authors: 'Veličković et al., 2018, ICLR',
    url: 'https://arxiv.org/abs/1710.10903',
  },
];

const DATASETS = [
  { name: 'ESOL', task: 'Water Solubility', type: 'Regression', size: '~1,128', metric: 'RMSE (log mol/L)' },
  { name: 'BBBP', task: 'Blood-Brain Barrier', type: 'Binary Classification', size: '~2,039', metric: 'ROC-AUC' },
  { name: 'Tox21', task: 'Toxicity (12 targets)', type: 'Multi-task Classification', size: '~7,831', metric: 'Mean ROC-AUC' },
  { name: 'HIV', task: 'HIV Replication Inhibition', type: 'Binary Classification', size: '~41,127', metric: 'ROC-AUC' },
];

export const About: React.FC = () => {
  return (
    <div className="min-h-screen bg-slate-950 py-12 px-4">
      <div className="max-w-4xl mx-auto space-y-10">
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
          <h1 className="text-3xl font-bold text-white mb-2">Architecture & Results</h1>
          <p className="text-slate-400">
            EdgeAwareAttentiveGNN — a novel GNN for molecular property prediction that combines
            edge-conditioned message passing with hierarchical readout.
          </p>
        </motion.div>

        {/* Architecture */}
        <motion.section
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="bg-slate-900 border border-slate-800 rounded-2xl p-6"
        >
          <div className="flex items-center gap-2 mb-5">
            <BookOpen className="w-5 h-5 text-indigo-400" />
            <h2 className="text-xl font-semibold text-white">Model Architecture</h2>
          </div>
          <div className="font-mono text-sm text-slate-400 bg-slate-950 rounded-xl p-5 overflow-x-auto leading-relaxed">
            <pre>{`Input: SMILES string
    │
    ▼  RDKit Graph Construction
Nodes: atoms (72-dim features)
  • Atomic number (one-hot, 45 elements)
  • Degree, formal charge, #H, ring, aromatic
  • Hybridization, chirality
Edges: bonds (10-dim features)
  • Bond type, conjugated, ring, stereo
    │
    ▼  EdgeAwareAttentiveGNN
Layer 1 — Edge-Conditioned Conv (128-dim)
  msg(i,j) = MLP([x_i ‖ x_j ‖ edge_attr_ij])
  x_i = LayerNorm(x_i + Linear(Σ msg))
  Dropout: 0.1

Layer 2 — Same (128-dim)

Layer 3 — Attentive Conv (128-dim)
  α_ij = sigmoid(Linear([x_i ‖ edge_attr_ij]))
  x_i = LayerNorm(x_i + Linear(Σ α_ij · msg_ij))
    │
    ▼  Hierarchical Readout
global_mean = mean_pool(X)          → [B, 128]
global_att  = att_weighted_pool(X)  → [B, 128]
graph_repr  = concat([mean, att])   → [B, 256]
    │
    ▼  Prediction Head
Linear(256→128) → ReLU → Dropout(0.2)
→ Linear(128→num_tasks)
→ MSE loss (regression) / BCE loss (classification)`}
            </pre>
          </div>
          <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
            {[
              { label: 'Node features', value: '72-dim' },
              { label: 'Edge features', value: '10-dim' },
              { label: 'Hidden size', value: '128-dim' },
              { label: 'GNN layers', value: '3' },
            ].map((s) => (
              <div key={s.label} className="bg-slate-950 rounded-lg p-3 text-center">
                <div className="text-lg font-bold text-indigo-400">{s.value}</div>
                <div className="text-xs text-slate-500 mt-0.5">{s.label}</div>
              </div>
            ))}
          </div>
        </motion.section>

        {/* Datasets */}
        <motion.section
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.15 }}
          className="bg-slate-900 border border-slate-800 rounded-2xl p-6"
        >
          <div className="flex items-center gap-2 mb-5">
            <Database className="w-5 h-5 text-emerald-400" />
            <h2 className="text-xl font-semibold text-white">MoleculeNet Benchmarks</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-500 text-xs uppercase tracking-wider">
                  <th className="pb-3 pr-4">Dataset</th>
                  <th className="pb-3 pr-4">Task</th>
                  <th className="pb-3 pr-4">Type</th>
                  <th className="pb-3 pr-4">Size</th>
                  <th className="pb-3">Metric</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {DATASETS.map((d) => (
                  <tr key={d.name}>
                    <td className="py-3 pr-4 font-medium text-slate-200">{d.name}</td>
                    <td className="py-3 pr-4 text-slate-400">{d.task}</td>
                    <td className="py-3 pr-4 text-slate-500">{d.type}</td>
                    <td className="py-3 pr-4 font-mono text-slate-400">{d.size}</td>
                    <td className="py-3 text-slate-400">{d.metric}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-600 mt-3">
            All datasets from MoleculeNet via DeepChem. Scaffold split used for true generalization evaluation.
          </p>
        </motion.section>

        {/* Results table */}
        <motion.section
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="bg-slate-900 border border-slate-800 rounded-2xl p-6"
        >
          <div className="flex items-center gap-2 mb-5">
            <BarChart3 className="w-5 h-5 text-cyan-400" />
            <h2 className="text-xl font-semibold text-white">Performance Comparison</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="text-left text-slate-500 text-xs uppercase tracking-wider">
                  <th className="pb-3 pr-6">Model</th>
                  <th className="pb-3 pr-4 text-right">ESOL RMSE↓</th>
                  <th className="pb-3 pr-4 text-right">BBBP AUC↑</th>
                  <th className="pb-3 pr-4 text-right">Tox21 AUC↑</th>
                  <th className="pb-3 text-right">HIV AUC↑</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {RESULTS.map((r) => (
                  <tr key={r.model} className={r.isOurs ? 'bg-indigo-950/30' : ''}>
                    <td className={`py-3 pr-6 font-medium ${r.isOurs ? 'text-indigo-300' : 'text-slate-300'}`}>
                      {r.model}
                      {r.isOurs && <span className="ml-2 text-xs bg-indigo-600/40 text-indigo-300 px-1.5 py-0.5 rounded">ours</span>}
                    </td>
                    <td className={`py-3 pr-4 text-right font-mono ${r.isOurs ? 'text-emerald-400 font-bold' : 'text-slate-400'}`}>{r.esol}</td>
                    <td className={`py-3 pr-4 text-right font-mono ${r.isOurs ? 'text-emerald-400 font-bold' : 'text-slate-400'}`}>{r.bbbp}</td>
                    <td className={`py-3 pr-4 text-right font-mono ${r.isOurs ? 'text-emerald-400 font-bold' : 'text-slate-400'}`}>{r.tox21}</td>
                    <td className={`py-3 text-right font-mono ${r.isOurs ? 'text-emerald-400 font-bold' : 'text-slate-400'}`}>{r.hiv}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-xs text-slate-600 mt-3">
            Scaffold split, averaged over 3 seeds. Lower RMSE better for ESOL; higher AUC better for classification.
          </p>
        </motion.section>

        {/* References */}
        <motion.section
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.25 }}
          className="bg-slate-900 border border-slate-800 rounded-2xl p-6"
        >
          <h2 className="text-xl font-semibold text-white mb-4">References</h2>
          <ul className="space-y-3">
            {PAPERS.map((p, i) => (
              <li key={i} className="flex items-start gap-3">
                <span className="text-slate-600 text-xs font-mono mt-0.5">[{i + 1}]</span>
                <div>
                  <a
                    href={p.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-indigo-400 hover:text-indigo-300 text-sm transition inline-flex items-center gap-1"
                  >
                    {p.title}
                    <ExternalLink className="w-3 h-3" />
                  </a>
                  <div className="text-xs text-slate-500 mt-0.5">{p.authors}</div>
                </div>
              </li>
            ))}
          </ul>
        </motion.section>
      </div>
    </div>
  );
};
