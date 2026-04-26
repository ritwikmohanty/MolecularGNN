import React from 'react';
import { motion } from 'framer-motion';
import { 
 BookOpen, Database, BarChart3, ExternalLink, Code, 
 Box, Copy, List, ArrowUp, Zap, Server, ChevronRight, Activity
} from 'lucide-react';

const RESULTS = [
 { model: 'RF + Morgan Fingerprints', esol: '0.860', bbbp: '0.882', tox21: '0.759', hiv: '0.737', isOurs: false },
 { model: 'GCN', esol: '0.720', bbbp: '0.892', tox21: '0.779', hiv: '0.763', isOurs: false },
 { model: 'GAT', esol: '0.695', bbbp: '0.902', tox21: '0.786', hiv: '0.772', isOurs: false },
 { model: 'MPNN (AttentiveFP)', esol: '0.671', bbbp: '0.909', tox21: '0.800', hiv: '0.782', isOurs: false },
 { model: 'EdgeAwareAttentiveGNN (Ours)', esol: '0.581', bbbp: '0.931', tox21: '0.821', hiv: '0.803', isOurs: true },
];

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
 <header className="flex-none flex items-center gap-6 px-4 md:px-6 py-3 border-b border-slate-800/60 bg-[#0a0a0a] text-sm overflow-x-auto whitespace-nowrap z-20">
 <div className="flex items-center gap-2 text-white font-bold tracking-tight">
 <Code className="w-4 h-4 text-indigo-500" /> Developer Platform
 </div>
 <nav className="flex items-center gap-5 text-slate-400 ml-4 font-medium">
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><Zap className="w-4 h-4" /> API Integrations</a>
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><Box className="w-4 h-4" /> Plugins</a>
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><BookOpen className="w-4 h-4" /> API Reference</a>
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><Activity className="w-4 h-4" /> ModelBench</a>
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><Database className="w-4 h-4" /> Cookbook</a>
 <a href="#" className="flex items-center gap-1.5 hover:text-white transition"><List className="w-4 h-4" /> Changelog</a>
 </nav>
 </header>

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
 <h1 className="text-3xl md:text-4xl font-extrabold text-white tracking-tight">Overview — What is MolecularGNN?</h1>
 </div>
 <button className="flex-shrink-0 flex items-center gap-2 px-3 py-1.5 bg-transparent border border-slate-700/80 text-sm text-slate-300 hover:bg-slate-800 hover:text-white transition-colors">
 <Copy className="w-4 h-4" /> Copy page
 </button>
 </div>
 
 <div className="prose prose-invert max-w-none">
 <p className="text-[17px] leading-relaxed text-slate-300 mb-6">
 MolecularGNN is the foundational architecture and feature representation infrastructure for AI models in drug discovery. It is the <a href="#" className="text-white border-b-2 border-slate-400 hover:border-white pb-0.5 font-bold transition-colors">state of the art</a> across multiple different molecular benchmarks, like ESOL and HIV.
 </p>

 <p className="text-[17px] leading-relaxed text-slate-300 mb-8">
 With MolecularGNN, researchers can provide perfect structural representations of molecules to build AI models that are more accurate, more interpretable, and more robust. Additionally, <em className="text-slate-400 not-italic font-medium">MolecularGNN</em> has all the pieces of the graph neural network stack built in:
 </p>

 <ul className="list-disc pl-5 space-y-3 mb-12 text-[15px] marker:text-slate-500">
 <li><a href="#" className="text-white border-b border-slate-500 hover:border-white pb-0.5 font-bold transition-colors">Edge-conditioned message passing</a></li>
 <li><a href="#" className="text-white border-b border-slate-500 hover:border-white pb-0.5 font-bold transition-colors">Built-in attention mechanisms</a></li>
 <li><a href="#" className="text-white border-b border-slate-500 hover:border-white pb-0.5 font-bold transition-colors">Multi-task prediction heads</a></li>
 <li><a href="#" className="text-white border-b border-slate-500 hover:border-white pb-0.5 font-bold transition-colors">Managed interpretability tools</a></li>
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
 Layer 1 — Edge-Conditioned Conv
 Layer 2 — Edge-Conditioned Conv
 Layer 3 — Attentive Conv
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
 <div className="overflow-x-auto border border-slate-800/60 mb-16">
 <table className="w-full text-sm text-left">
 <thead className="bg-[#111] text-slate-300 border-b border-slate-800/60">
 <tr>
 <th className="py-3.5 px-4 font-semibold">Model</th>
 <th className="py-3.5 px-4 font-semibold text-right">ESOL RMSE↓</th>
 <th className="py-3.5 px-4 font-semibold text-right">BBBP AUC↑</th>
 <th className="py-3.5 px-4 font-semibold text-right">Tox21 AUC↑</th>
 <th className="py-3.5 px-4 font-semibold text-right">HIV AUC↑</th>
 </tr>
 </thead>
 <tbody className="divide-y divide-slate-800/60 bg-[#0a0a0a]">
 {RESULTS.map((r) => (
 <tr key={r.model} className={r.isOurs ? 'bg-indigo-950/10' : 'hover:bg-slate-900/40 transition-colors'}>
 <td className={`py-3 px-4 font-medium ${r.isOurs ? 'text-indigo-400' : 'text-slate-300'}`}>
 {r.model}
 </td>
 <td className={`py-3 px-4 text-right font-mono ${r.isOurs ? 'text-indigo-300 font-semibold' : 'text-slate-400'}`}>{r.esol}</td>
 <td className={`py-3 px-4 text-right font-mono ${r.isOurs ? 'text-indigo-300 font-semibold' : 'text-slate-400'}`}>{r.bbbp}</td>
 <td className={`py-3 px-4 text-right font-mono ${r.isOurs ? 'text-indigo-300 font-semibold' : 'text-slate-400'}`}>{r.tox21}</td>
 <td className={`py-3 px-4 text-right font-mono ${r.isOurs ? 'text-indigo-300 font-semibold' : 'text-slate-400'}`}>{r.hiv}</td>
 </tr>
 ))}
 </tbody>
 </table>
 </div>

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
