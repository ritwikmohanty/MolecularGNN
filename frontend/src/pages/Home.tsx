import React from 'react';
import { Link } from 'react-router-dom';
import { Code } from 'lucide-react';

export const Home: React.FC = () => {
 return (
 <div className="min-h-screen bg-[#000000] text-slate-200 font-sans selection:bg-indigo-500/30">
 {/* Top Navbar */}
 

 {/* Main Container - max width and bordered */}
 <main className="max-w-7xl mx-auto border-x border-slate-800 min-h-screen">
 
 {/* Hero Section */}
 <section className="relative border-b border-slate-800 overflow-hidden bg-[#000000]">
 {/* Background Grid */}
 <div className="absolute inset-0 z-0 pointer-events-none opacity-[0.15]">
 <svg className="h-full w-full" xmlns="http://www.w3.org/2000/svg">
 <defs>
 <pattern id="hero-grid" width="40" height="40" patternUnits="userSpaceOnUse">
 <path d="M0 40V0H40" fill="none" stroke="currentColor" strokeWidth="1" className="text-slate-500"/>
 </pattern>
 </defs>
 <rect width="100%" height="100%" fill="url(#hero-grid)" />
 </svg>
 </div>

 <div className="flex justify-between items-center px-6 py-3 border-b border-slate-800 font-mono text-[10px] text-slate-500 uppercase tracking-widest relative z-10 bg-[#000000]">
 <span>MolecularGNN</span>
 <span>Research Project</span>
 </div>
 
 <div className="relative z-10 py-32 lg:py-48 px-6 flex flex-col items-center justify-center text-center max-w-5xl mx-auto">
 {/* Badge */}
 <div className="inline-flex items-center gap-2 px-3 py-1 border border-indigo-500/30 bg-indigo-500/10 text-indigo-400 text-[10px] font-mono uppercase tracking-widest mb-8">
 <span className="w-1.5 h-1.5 bg-indigo-500"></span>
 Graph neural networks for molecular property prediction
 </div>

 {/* Massive Headline */}
 <h1 className="text-5xl md:text-7xl lg:text-8xl font-bold tracking-tighter text-white mb-6 leading-[1.1]">
 THE FOUNDATION FOR <br />
 <span className="text-transparent" style={{ WebkitTextStroke: '1px #6366f1' }}>COMPUTATIONAL</span> CHEMISTRY.
 </h1>
 
 <p className="text-slate-400 text-lg md:text-xl font-light max-w-2xl leading-relaxed">
 A student research project on graph neural networks for molecular property prediction.
          Predict solubility, toxicity and blood-brain barrier permeability straight from a SMILES
          string, and see which atoms the model leaned on.
 </p>

 {/* CTA Group */}
 <div className="flex flex-col sm:flex-row items-center gap-4 mt-12">
 <Link to="/predict" className="bg-white text-black font-semibold px-8 py-3.5 text-sm hover:bg-slate-200 transition-colors flex items-center gap-2">
 Open Playground <Code className="w-4 h-4" />
 </Link>
 <div className="flex items-center bg-[#050505] border border-slate-800 text-slate-400 font-mono text-sm px-6 py-3.5 hover:border-slate-700 transition-colors cursor-text selection:bg-indigo-500/30">
 <span className="text-indigo-500 mr-3">$</span> npm install @molecular/gnn
 </div>
 </div>
 
 {/* Trust bar mini */}
 <div className="mt-16 pt-8 border-t border-slate-800/50 flex flex-col items-center w-full max-w-lg">
 <span className="text-[10px] font-mono text-slate-600 uppercase tracking-widest mb-4">Powered by</span>
 <div className="flex items-center justify-center gap-8 opacity-40 grayscale">
 {/* Just structural representations of partner logos */}
 <div className="font-bold text-lg tracking-tighter">PyTorch</div>
 <div className="font-bold text-lg tracking-tighter">FastAPI</div>
 <div className="font-bold text-lg tracking-tighter">RDKit</div>
 </div>
 </div>
 </div>
 </section>

 {/* Split Section */}
 <section className="grid grid-cols-1 lg:grid-cols-2 border-b border-slate-800">
 
 {/* Left Column */}
 <div className="border-r border-slate-800 p-8 lg:p-12 flex flex-col">
 <div className="font-mono text-[10px] text-indigo-400 uppercase tracking-widest mb-8">
 For Developers & Teams
 </div>
 
 <h2 className="text-3xl font-semibold text-white mb-6">
 The MolecularGNN API
 </h2>
 
 <p className="text-slate-400 text-[15px] leading-relaxed mb-12">
 A small FastAPI service over the trained models. One endpoint takes a SMILES string and
          returns per-task predictions plus a per-atom importance score for the molecular graph.
 </p>
 
 <div className="grid grid-cols-3 gap-6 mb-12">
 <div>
 <div className="text-2xl font-bold text-white mb-1">4</div>
 <div className="text-xs text-slate-500">MoleculeNet benchmarks</div>
 </div>
 <div>
 <div className="text-2xl font-bold text-white mb-1">4</div>
 <div className="text-xs text-slate-500">Models: GCN, GAT, MPNN, ours</div>
 </div>
 <div>
 <div className="text-2xl font-bold text-white mb-1">73 / 10</div>
 <div className="text-xs text-slate-500">Atom / bond feature dims</div>
 </div>
 </div>
 
 <div className="text-xs text-slate-500 mb-12">
 Self-hostable • Scaffold split • RDKit featurisation
 </div>
 
 <div className="mt-auto">
 <Link to="/about" className="w-full py-4 bg-indigo-600 hover:bg-indigo-700 text-white flex items-center justify-center gap-2 font-medium transition-colors">
 <Code className="w-4 h-4" /> Start building →
 </Link>
 </div>
 </div>

 {/* Right Column */}
 <div className="p-8 lg:p-12 flex flex-col bg-[#050505]">
 <div className="font-mono text-[10px] text-orange-600 uppercase tracking-widest mb-8">
 For Everyone
 </div>
 
 <h2 className="text-3xl font-semibold text-white mb-6">
 Personal Predictor
 </h2>
 
 <p className="text-slate-400 text-[15px] leading-relaxed mb-12">
 One single unified model across everything you screen. What you test on one AI, every 
 pipeline remembers.
 </p>
 
 <div className="flex flex-col mb-12">
 <div className="flex justify-between items-center py-4 border-b border-slate-800 text-sm">
 <span className="text-slate-300 font-medium">Web Interface</span>
 <span className="text-slate-500 text-xs">Control panel for your compounds</span>
 </div>
 <div className="flex justify-between items-center py-4 border-b border-slate-800 text-sm">
 <span className="text-slate-300 font-medium">Jupyter · Colab · Python</span>
 <span className="text-slate-500 text-xs">Research plugins</span>
 </div>
 <div className="flex justify-between items-center py-4 border-b border-slate-800 text-sm">
 <span className="text-slate-300 font-medium">Batch Processor</span>
 <span className="text-slate-500 text-xs">One-click screening</span>
 </div>
 </div>
 
 <div className="text-xs font-mono text-slate-500 mb-12">
 <span className="text-white font-bold">10,000+</span> compounds screened
 </div>
 
 <div className="mt-auto">
 <Link to="/predict" className="w-full py-4 bg-[#7A3E26] hover:bg-[#8A4E36] text-white flex items-center justify-center gap-2 font-medium transition-colors">
 Get Personal Predictor →
 </Link>
 </div>
 </div>

 </section>

 {/* Next Section placeholder */}
 <section className="border-b border-slate-800">
 <div className="flex justify-between items-center px-6 py-3 border-b border-slate-800 font-mono text-[10px] text-slate-500 uppercase tracking-widest bg-[#000000]">
 <span>The Context Stack</span>
 <span>[ 2/8 ]</span>
 </div>
 <div className="h-48 bg-[#000000]"></div>
 </section>
 </main>
 </div>
 );
};
