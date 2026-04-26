import React, { useState, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import { AlertCircle, ChevronDown, ChevronUp, FlaskConical, AlertTriangle, Code, ArrowRight, Activity } from 'lucide-react';
import { MoleculeInput } from '../components/MoleculeInput';
import { MoleculeGraphView } from '../components/MoleculeGraph';
import { PropertyCard } from '../components/PropertyCard';
import { ConfidenceBar } from '../components/ConfidenceBar';
import { ModelSelector } from '../components/ModelSelector';
import { ExampleMolecules, EXAMPLES } from '../components/ExampleMolecules';
import { usePrediction } from '../hooks/usePrediction';
import type { PredictionRequest } from '../types/molecule';

const EMPTY_GRAPH = { nodes: [], edges: [] };

export const Predict: React.FC = () => {
 const [smilesInput, setSmilesInput] = useState('');
 const [model, setModel] = useState<PredictionRequest['model']>('proposed');
 const [dataset, setDataset] = useState<PredictionRequest['dataset']>('esol');
 const [highlightMode, setHighlightMode] = useState<'element' | 'importance'>('element');
 const [showRaw, setShowRaw] = useState(false);

 const { status, data, error, predict } = usePrediction();

 const runPredict = useCallback((smiles: string, m = model, d = dataset) => {
 predict({ smiles, model: m, dataset: d });
 }, [predict, model, dataset]);

 const handleSubmit = useCallback((canonicalSmiles: string) => {
 setSmilesInput(canonicalSmiles);
 runPredict(canonicalSmiles);
 }, [runPredict]);

 const handleRandomize = useCallback(() => {
 const mol = EXAMPLES[Math.floor(Math.random() * EXAMPLES.length)];
 setSmilesInput(mol.smiles);
 runPredict(mol.smiles);
 }, [runPredict]);

 const handleExampleSelect = useCallback((smiles: string) => {
 setSmilesInput(smiles);
 runPredict(smiles);
 }, [runPredict]);

 const handleModelChange = useCallback((m: PredictionRequest['model']) => {
 setModel(m);
 if (smilesInput) runPredict(smilesInput, m, dataset);
 }, [smilesInput, dataset, runPredict]);

 const handleDatasetChange = useCallback((d: PredictionRequest['dataset']) => {
 setDataset(d);
 if (smilesInput) runPredict(smilesInput, model, d);
 }, [smilesInput, model, runPredict]);

 const graph = data?.graph ?? EMPTY_GRAPH;
 const loading = status === 'loading';

 return (
 <div className="min-h-screen bg-[#000000] text-slate-300 font-sans flex flex-col selection:bg-indigo-500/30">
 {/* Top Navbar */}
 <header className="flex-none flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-[#000000] text-sm z-20">
 <Link to="/" className="flex items-center gap-2 text-white font-bold tracking-tight text-lg hover:text-indigo-400 transition-colors">
 <Code className="w-5 h-5 text-indigo-500" /> MolecularGNN
 </Link>
 <nav className="hidden md:flex items-center gap-6 text-slate-400 font-medium">
 <Link to="/about" className="hover:text-white transition-colors">Research</Link>
 <a href="#" className="hover:text-white transition-colors">Pricing</a>
 <Link to="/about" className="hover:text-white transition-colors">Docs</Link>
 <a href="#" className="text-white transition-colors border-b-2 border-indigo-500 pb-0.5">Playground</a>
 </nav>
 <div className="flex items-center gap-4">
 <button className="px-4 py-1.5 border border-slate-700 bg-black text-white hover:bg-slate-900 transition-colors text-sm font-medium flex items-center gap-2">
 Login <ArrowRight className="w-3 h-3" />
 </button>
 </div>
 </header>

 {/* Workspace Area */}
 <main className="flex-1 max-w-7xl w-full mx-auto border-x border-slate-800 flex flex-col lg:flex-row">
 
 {/* Left column - Controls */}
 <div className="w-full lg:w-5/12 border-b lg:border-b-0 lg:border-r border-slate-800 bg-[#000000] flex flex-col">
 
 <div className="px-6 py-4 border-b border-slate-800 bg-[#050505]">
 <div className="font-mono text-[10px] text-indigo-400 uppercase tracking-widest mb-1">
 Playground
 </div>
 <h1 className="text-2xl font-bold text-white">Model Interface</h1>
 <p className="text-slate-400 text-sm mt-1">
 Evaluate compounds through the MolecularGNN API.
 </p>
 </div>

 <div className="p-6 border-b border-slate-800">
 <MoleculeInput
 value={smilesInput}
 onChange={setSmilesInput}
 onSubmit={handleSubmit}
 onRandomize={handleRandomize}
 loading={loading}
 />
 <div className="mt-4 pt-4 border-t border-slate-800/60">
 <ExampleMolecules onSelect={handleExampleSelect} />
 </div>
 </div>

 <div className="p-6 bg-[#030303] flex-1">
 <ModelSelector
 model={model}
 dataset={dataset}
 onModelChange={handleModelChange}
 onDatasetChange={handleDatasetChange}
 />
 </div>
 </div>

 {/* Right column - Results */}
 <div className="w-full lg:w-7/12 flex flex-col bg-[#050505] min-h-[500px]">
 
 {/* Top Bar */}
 <div className="px-6 py-3 border-b border-slate-800 flex justify-between items-center bg-[#000000]">
 <span className="font-mono text-[10px] text-slate-500 uppercase tracking-widest">
 Output & Analysis
 </span>
 <div className="flex border border-slate-700 text-xs">
 {(['element', 'importance'] as const).map((mode) => (
 <button key={mode} onClick={() => setHighlightMode(mode)}
 className={`px-4 py-1.5 transition font-medium ${
 highlightMode === mode
 ? 'bg-white text-black'
 : 'bg-transparent text-slate-400 hover:text-slate-200'
 }`}>
 {mode === 'element' ? 'Structure' : 'Importance'}
 </button>
 ))}
 </div>
 </div>

 <AnimatePresence mode="wait">
 {error ? (
 <motion.div
 initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
 className="m-6 flex items-start gap-3 bg-red-950/20 border border-red-900/50 p-4 text-red-400 text-sm"
 >
 <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
 <div>
 <div className="font-medium text-red-300">Inference Failed</div>
 <div className="mt-1 text-xs">{error}</div>
 <div className="text-red-500 text-xs mt-2 font-mono bg-red-950/30 p-2 border border-red-900/30">
 cd backend &amp;&amp; uvicorn api:app --reload
 </div>
 </div>
 </motion.div>
 ) : !data && !loading ? (
 <div className="flex-1 flex flex-col items-center justify-center text-slate-500 p-12 text-center">
 <FlaskConical className="w-12 h-12 mb-4 opacity-20" />
 <p className="text-lg font-medium text-slate-400">Ready for inference</p>
 <p className="text-sm mt-2 max-w-sm">Enter a SMILES string or select an example on the left to begin predicting molecular properties.</p>
 </div>
 ) : (
 <div className="flex-1 flex flex-col">
 
 {data?.isMock && (
 <div className="flex items-center gap-3 bg-amber-950/20 border-b border-amber-900/30 px-6 py-3 text-amber-500 text-xs">
 <AlertTriangle className="w-4 h-4 shrink-0" />
 <span>
 <strong>Demo Mode</strong>: Model checkpoints not found. Run <code className="font-mono bg-amber-950/50 px-1 py-0.5 border border-amber-900/50">python train_all.py</code> to train models.
 </span>
 </div>
 )}

 {/* Graph Container */}
 <div className="flex-1 p-6 flex items-center justify-center relative border-b border-slate-800 min-h-[300px]">
 {loading ? (
 <GraphSkeleton />
 ) : (
 <MoleculeGraphView graph={graph} highlightMode={highlightMode} width={500} height={350} />
 )}
 </div>

 {/* Properties Container */}
 <div className="p-6 bg-[#000000]">
 <div className="text-xs font-bold text-white uppercase tracking-wider mb-4 flex items-center gap-2">
 <Activity className="w-4 h-4 text-indigo-500" /> Predictions
 </div>
 
 {loading ? (
 <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
 {[0, 1].map(i => (
 <div key={i} className="border border-slate-800 p-4 bg-slate-900/20 animate-pulse">
 <div className="h-3 bg-slate-800/50 w-2/3 mb-3" />
 <div className="h-8 bg-slate-800/50 w-1/2 mb-3" />
 <div className="h-1 bg-slate-800/50 w-full" />
 </div>
 ))}
 </div>
 ) : data && (
 <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
 <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
 {data.predictions.map((p, i) => (
 <PropertyCard key={p.taskName} prediction={p} index={i} />
 ))}
 </div>
 {data.predictions.some(p => p.confidence != null) && (
 <div className="mt-4 border border-slate-800 p-4 bg-[#050505]">
 <ConfidenceBar confidence={data.predictions[0].confidence ?? 0.5} />
 </div>
 )}
 </motion.div>
 )}
 </div>

 {/* Raw Output Toggle */}
 {data && !loading && (
 <div className="border-t border-slate-800 bg-[#020202]">
 <button onClick={() => setShowRaw(v => !v)}
 className="w-full flex items-center justify-between px-6 py-4 text-xs font-mono text-slate-500 hover:text-white hover:bg-slate-900/30 transition-colors">
 <span>[ VIEW_RAW_JSON ]</span>
 {showRaw ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
 </button>
 <AnimatePresence>
 {showRaw && (
 <motion.div
 initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }}
 className="overflow-hidden border-t border-slate-800">
 <pre className="p-6 text-[11px] text-indigo-300 font-mono overflow-auto max-h-64 bg-[#050505]">
 {JSON.stringify({
 ...data,
 graph: `{${data.graph.nodes.length} nodes, ${data.graph.edges.length} edges}`,
 }, null, 2)}
 </pre>
 </motion.div>
 )}
 </AnimatePresence>
 </div>
 )}

 </div>
 )}
 </AnimatePresence>
 
 </div>
 </main>
 </div>
 );
};

const GraphSkeleton: React.FC = () => (
 <div className="w-full h-full min-h-[300px] flex flex-col items-center justify-center gap-4 text-slate-600 bg-[#050505]">
 <div className="relative w-12 h-12">
 <div className="absolute inset-0 border-2 border-indigo-500/20 animate-ping" />
 <div className="absolute inset-0 border-2 border-indigo-500/40 border-t-transparent animate-spin" />
 </div>
 <div className="text-center font-mono">
 <div className="text-xs text-indigo-400 uppercase tracking-widest">Inference Active</div>
 <div className="text-[10px] text-slate-500 mt-1">Processing molecular graph...</div>
 </div>
 </div>
);

