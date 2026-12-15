import React from 'react';
import { motion } from 'framer-motion';
import { 
 Database, ExternalLink, Code, 
 Box, Copy, List, ArrowUp, Zap, Server, ChevronRight, Activity
} from 'lucide-react';

// Benchmark numbers are generated, never typed here.
// backend/aggregate_results.py reads backend/experiments/runs/*.json and writes
// src/data/results.json, so this page and the README always show the same values.
import resultsData from '../data/results.json';

const PENDING = 'n/a';

type Cell = { mean: number; std: number; n: number };

const RESULT_DATASETS = resultsData.datasets as Array<{
 key: string; label: string; metric: string; better: string;
}>;
const RESULT_ROWS = resultsData.rows as Array<{
 model: string; label: string; isOurs: boolean; cells: Record<string, Cell>;
}>;

/** "1.052 ± 0.016", or "1.079 (1 seed)" when there is no spread to report. */
function formatCell(cell: Cell | undefined): string {
 if (!cell) return PENDING;
 if (cell.n < 2) return `${cell.mean.toFixed(3)} (1 seed)`;
 return `${cell.mean.toFixed(3)} ± ${cell.std.toFixed(3)}`;
}

/** Best value in a column, so the leader can be highlighted. */
function bestFor(key: string, better: string): number | null {
 const vals = RESULT_ROWS.map((r) => r.cells[key]?.mean).filter(
 (v): v is number => typeof v === 'number',
 );
 if (!vals.length) return null;
 return better === 'lower' ? Math.min(...vals) : Math.max(...vals);
}

const PAPERS = [
 {
 title: 'AttentiveFP: Pushing the Boundaries of Molecular Representation',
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
 { name: 'BBBP', task: 'Blood-Brain Barrier', type: 'Binary Class', size: '~2,039', metric: 'ROC-AUC' },
 { name: 'Tox21', task: 'Toxicity (12 targets)', type: 'Multi-task Class', size: '~7,831', metric: 'Mean ROC-AUC' },
 { name: 'HIV', task: 'HIV Replication Inhibition', type: 'Binary Class', size: '~41,127', metric: 'ROC-AUC' },
];

export const About: React.FC = () => {
 return (
 <div className="h-screen bg-[#0a0a0a] text-slate-300 font-sans flex flex-col selection:bg-indigo-500/30">
 {/* Top Navbar */}
 

 <div className="flex flex-1 overflow-hidden">
 {/* Left Sidebar */}
 <aside className="w-64 border-r border-slate-800/60 overflow-y-auto hidden md:block bg-[#0a0a0a] z-10 flex-shrink-0 relative">
 {/* Scroll fade overlay */}
 <div className="sticky top-0 h-4 from-[#0a0a0a] z-10" />
 
 <div className="px-4 py-2 space-y-8 pb-10">
 <div>
 <ul className="space-y-1 text-sm font-medium">
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><Server className="w-4 h-4"/> GNN vs CNNs</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><Database className="w-4 h-4"/> Message Passing</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><Activity className="w-4 h-4"/> Multi-task Learning</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><Code className="w-4 h-4"/> Explainability</a></li>
 </ul>
 </div>

 <div>
 <h3 className="text-xs font-bold text-white mb-3 px-3">Using MolecularGNN</h3>
 <ul className="space-y-1 text-sm font-medium">
 <li><a href="#" className="text-white bg-slate-800/50 flex items-center gap-3 px-3 py-2 border border-slate-700/50">Overview</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><ChevronRight className="w-4 h-4"/> Benchmarks</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center justify-between px-3 py-2"><span>Manage Models</span> <ChevronRight className="w-3 h-3"/></a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2">Use Cases</a></li>
 </ul>
 </div>

 <div>
 <h3 className="text-xs font-bold text-white mb-3 px-3">Connectors and sync</h3>
 <ul className="space-y-1 text-sm font-medium">
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2"><Box className="w-4 h-4"/> Overview</a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center justify-between px-3 py-2"><span className="flex items-center gap-3"><Zap className="w-4 h-4"/> Connectors</span> <ChevronRight className="w-3 h-3"/></a></li>
 <li><a href="#" className="text-slate-400 hover:text-slate-200 flex items-center gap-3 px-3 py-2">Troubleshooting</a></li>
 </ul>
 </div>
 </div>
 
 {/* Custom Scrollbar track styling */}
 <div className="absolute right-0 top-0 bottom-0 w-1 bg-slate-800/30 border-l border-slate-800/50">
 <div className="w-full h-32 bg-slate-600/50 mt-10"></div>
 </div>
 </aside>

 {/* Main Content */}
 <main className="flex-1 overflow-y-auto scroll-smooth">
 <div className="max-w-4xl mx-auto p-6 md:p-12 lg:pr-64 xl:pr-12 relative">
 
 <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
 {/* Breadcrumb & Header */}
 <div className="flex flex-col sm:flex-row justify-between items-start gap-4 mb-8">
 <div>
 <p className="text-slate-500 text-sm mb-2 font-medium">Getting Started</p>
 <h1 className="text-3xl md:text-4xl font-extrabold text-white tracking-tight">Overview: What is MolecularGNN?</h1>
 </div>
 <button className="flex-shrink-0 flex items-center gap-2 px-3 py-1.5 bg-transparent border border-slate-700/80 text-sm text-slate-300 hover:bg-slate-800 hover:text-white transition-colors">
 <Copy className="w-4 h-4" /> Copy page
 </button>
 </div>
 
 <div className="prose prose-invert max-w-none">
 <p className="text-[17px] leading-relaxed text-slate-300 mb-6">
 MolecularGNN is a student research project on graph neural networks for molecular property
                prediction. It implements an edge-conditioned, attention-pooled GNN alongside GCN, GAT and
                MPNN baselines, and evaluates them on four MoleculeNet benchmarks under a scaffold split.
                It has not been benchmarked against published state-of-the-art results.
 </p>

 <p className="text-[17px] leading-relaxed text-slate-300 mb-8">
 Molecules are featurised from SMILES with RDKit into atom and bond feature vectors, so the model
                reads chemical structure directly rather than a fingerprint. <em className="text-slate-400 not-italic font-medium">MolecularGNN</em> includes:
 </p>

 <ul className="list-disc pl-5 space-y-3 mb-12 text-[15px] marker:text-slate-500">
 <li><span className="text-white font-bold">Edge-conditioned message passing</span></li>
 <li><span className="text-white font-bold">Built-in attention mechanisms</span></li>
 <li><span className="text-white font-bold">Multi-task prediction heads</span></li>
 <li><span className="text-white font-bold">Managed interpretability tools</span></li>
 </ul>
 
 <p className="text-[17px] leading-relaxed text-slate-400 mb-12">
 All this, coming together, makes MolecularGNN the best abstraction to provide to drug discovery pipelines.
 </p>

 {/* Code block with visual */}
 <h2 className="text-2xl font-bold text-white mb-6 tracking-tight flex items-center gap-2" id="how-it-works">
 How does it work? (at a glance)
 </h2>
 
 <div className="relative bg-[#0d0d0d] border border-slate-800/80 overflow-hidden mb-16 shadow-2xl">
 {/* Top Gradient Bar */}
 <div className="absolute top-0 left-0 right-0 h-1.5" />
 
 <div className="p-8 pb-10 flex flex-col items-center border-b border-slate-800/60 relative">
 {/* Decorative nodes */}
 <div className="absolute top-8 left-1/2 -translate-x-1/2 w-full max-w-sm flex justify-center text-xs font-mono text-slate-500">
 <span className="bg-slate-900 border border-slate-800 px-2 py-1">RDKit</span>
 <div className="w-8 border-t border-dashed border-slate-700 mt-2.5 mx-2"></div>
 <span className="bg-slate-900 border border-slate-800 px-2 py-1">GNN Layers</span>
 </div>

 <pre className="text-[13px] font-mono text-indigo-200 mt-12 bg-indigo-950/20 p-6 border border-indigo-900/30 w-full max-w-lg leading-relaxed shadow-inner">
 <span className="text-slate-400">Input:</span> SMILES string
 │
 ▼ RDKit Graph Construction
 Nodes: atoms (72-dim features)
 Edges: bonds (10-dim features)
 │
 ▼ EdgeAwareAttentiveGNN
 Layer 1: Edge-Conditioned Conv
 Layer 2: Edge-Conditioned Conv
 Layer 3: Attentive Conv
 │
 ▼ Hierarchical Readout
 </pre>
 </div>

 <div className="bg-[#050505] p-3 flex justify-between items-center text-sm text-slate-500">
 <span className="ml-2 font-medium">Ask a question about the architecture...</span>
 <div className="flex gap-2 items-center">
 <span className="text-xs font-medium text-slate-400">Ctrl+I</span>
 <button className="w-7 h-7 bg-slate-800 flex items-center justify-center text-slate-300 hover:bg-slate-700 hover:text-white transition-colors">
 <ArrowUp className="w-4 h-4"/>
 </button>
 </div>
 </div>
 </div>
 
 {/* Benchmarks Section */}
 <h2 className="text-2xl font-bold text-white mb-6 tracking-tight" id="benchmarks">Benchmarks & Datasets</h2>
 <div className="overflow-x-auto border border-slate-800/60 mb-16">
 <table className="w-full text-sm text-left">
 <thead className="bg-[#111] text-slate-300 border-b border-slate-800/60">
 <tr>
 <th className="py-3.5 px-4 font-semibold">Dataset</th>
 <th className="py-3.5 px-4 font-semibold">Task</th>
 <th className="py-3.5 px-4 font-semibold">Type</th>
 <th className="py-3.5 px-4 font-semibold text-right">Size</th>
 </tr>
 </thead>
 <tbody className="divide-y divide-slate-800/60 bg-[#0a0a0a]">
 {DATASETS.map((d) => (
 <tr key={d.name} className="hover:bg-slate-900/40 transition-colors">
 <td className="py-3 px-4 font-medium text-slate-200">{d.name}</td>
 <td className="py-3 px-4 text-slate-400">{d.task}</td>
 <td className="py-3 px-4 text-slate-400">{d.type}</td>
 <td className="py-3 px-4 font-mono text-slate-500 text-right">{d.size}</td>
 </tr>
 ))}
 </tbody>
 </table>
 </div>

 {/* Results Section */}
 <h2 className="text-2xl font-bold text-white mb-6 tracking-tight" id="results">Performance Comparison</h2>
 <p className="text-[15px] leading-relaxed text-slate-400 mb-6">
 Scaffold split, three seeds per cell, mean &plusmn; sample standard deviation. Every model
 shares one feature set, one split and one untuned configuration, so differences come from
 architecture rather than tuning. A bold value leads its column; overlapping spreads mean
 the gap is not meaningful.
 </p>
 <div className="overflow-x-auto border border-slate-800/60 mb-3">
 <table className="w-full text-sm text-left">
 <thead className="bg-[#111] text-slate-300 border-b border-slate-800/60">
 <tr>
 <th className="py-3.5 px-4 font-semibold">Model</th>
 {RESULT_DATASETS.map((d) => (
 <th key={d.key} className="py-3.5 px-4 font-semibold text-right whitespace-nowrap">
 {d.label} {d.metric.includes('RMSE') ? 'RMSE' : 'AUC'}
 {d.better === 'lower' ? '\u2193' : '\u2191'}
 </th>
 ))}
 {RESULT_DATASETS.length === 0 && (
 <th className="py-3.5 px-4 font-semibold text-right">Results</th>
 )}
 </tr>
 </thead>
 <tbody className="divide-y divide-slate-800/60 bg-[#0a0a0a]">
 {RESULT_ROWS.map((r) => (
 <tr key={r.model} className={r.isOurs ? 'bg-indigo-950/10' : 'hover:bg-slate-900/40 transition-colors'}>
 <td className={`py-3 px-4 font-medium ${r.isOurs ? 'text-indigo-400' : 'text-slate-300'}`}>
 {r.label}
 </td>
 {RESULT_DATASETS.map((d) => {
 const cell = r.cells[d.key];
 const best = bestFor(d.key, d.better);
 const leads = cell != null && best != null && Math.abs(cell.mean - best) < 1e-9;
 return (
 <td
 key={d.key}
 className={`py-3 px-4 text-right font-mono whitespace-nowrap ${
 leads ? 'text-white font-semibold' : 'text-slate-500'
 }`}
 >
 {formatCell(cell)}
 </td>
 );
 })}
 </tr>
 ))}
 {RESULT_ROWS.length === 0 && (
 <tr>
 <td className="py-6 px-4 text-slate-500" colSpan={2}>
 No runs logged yet. Run <code className="text-slate-300">python train_all.py</code>.
 </td>
 </tr>
 )}
 </tbody>
 </table>
 </div>
 <p className="text-xs text-slate-600 mb-16 font-mono">
 generated from backend/experiments/runs/ &middot; {resultsData.generated}
 </p>

 {/* References Section */}
 <h2 className="text-2xl font-bold text-white mb-6 tracking-tight" id="references">References</h2>
 <ul className="space-y-4 mb-20">
 {PAPERS.map((p, i) => (
 <li key={i} className="flex items-start gap-4 p-4 border border-slate-800/40 bg-slate-900/20 hover:border-slate-700 transition-colors">
 <div className="flex-shrink-0 w-8 h-8 bg-slate-800 flex items-center justify-center text-xs font-medium text-slate-400">
 {i + 1}
 </div>
 <div>
 <a
 href={p.url}
 target="_blank"
 rel="noopener noreferrer"
 className="text-white font-medium hover:text-indigo-400 transition-colors inline-flex items-center gap-1.5 mb-1"
 >
 {p.title}
 <ExternalLink className="w-3.5 h-3.5 text-slate-500" />
 </a>
 <div className="text-sm text-slate-400">{p.authors}</div>
 </div>
 </li>
 ))}
 </ul>

 </div>
 </motion.div>
 
 </div>
 </main>

 {/* Right Sidebar (Table of Contents) */}
 <aside className="w-64 p-8 hidden xl:block border-l border-slate-800/60 bg-[#0a0a0a] flex-shrink-0">
 <div className="sticky top-8">
 <h4 className="text-xs font-bold text-slate-200 uppercase tracking-wider mb-4 flex items-center gap-2">
 <List className="w-3.5 h-3.5" /> On this page
 </h4>
 <ul className="space-y-3 text-[13px] font-medium text-slate-400 border-l border-slate-800">
 <li><a href="#how-it-works" className="pl-4 border-l-2 -ml-[1px] border-indigo-500 text-indigo-400 block py-0.5">How does it work? (at a glance)</a></li>
 
 <li className="pl-4 py-0.5">
 <span className="text-slate-500 block mb-2">MolecularGNN is representation engineering.</span>
 <ul className="space-y-2 border-l border-slate-800 pl-3">
 <li><a href="#" className="hover:text-slate-200 block transition-colors">Graph Construction</a></li>
 <li><a href="#" className="hover:text-slate-200 block transition-colors">Message Passing</a></li>
 <li><a href="#" className="hover:text-slate-200 block transition-colors">Attention</a></li>
 <li><a href="#" className="hover:text-slate-200 block transition-colors">Multi-task prediction</a></li>
 </ul>
 </li>

 <li><a href="#benchmarks" className="pl-4 hover:text-slate-200 block py-0.5 transition-colors">Benchmarks & Datasets</a></li>
 <li><a href="#results" className="pl-4 hover:text-slate-200 block py-0.5 transition-colors">Performance Comparison</a></li>
 <li><a href="#references" className="pl-4 hover:text-slate-200 block py-0.5 transition-colors">References</a></li>
 </ul>
 
 <div className="mt-8 pt-6 border-t border-slate-800/60">
 <a href="#" className="text-[13px] font-medium text-slate-400 hover:text-white transition-colors flex items-center gap-1.5">
 Next steps <ChevronRight className="w-3.5 h-3.5" />
 </a>
 </div>
 </div>
 </aside>
 </div>
 </div>
 );
};
