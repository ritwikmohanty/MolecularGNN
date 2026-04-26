import React, { useState, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { AlertCircle, ChevronDown, ChevronUp, FlaskConical, AlertTriangle } from 'lucide-react';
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
    <div className="min-h-screen bg-slate-950 py-8 px-4">
      <div className="max-w-6xl mx-auto">
        <div className="mb-6">
          <h1 className="text-2xl font-bold text-white flex items-center gap-2">
            <FlaskConical className="w-6 h-6 text-indigo-400" />
            Molecular Property Prediction
          </h1>
          <p className="text-slate-400 text-sm mt-1">
            Enter a SMILES string to predict solubility, toxicity, and more using Graph Neural Networks.
          </p>
        </div>

        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: -8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              className="mb-4 flex items-start gap-3 bg-red-950/50 border border-red-800/60 rounded-xl px-4 py-3 text-red-300 text-sm"
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <div>
                <div className="font-medium">Prediction failed</div>
                <div className="text-red-400/80 text-xs mt-0.5">{error}</div>
                <div className="text-red-400/60 text-xs mt-1">
                  Make sure the backend is running:{' '}
                  <code className="font-mono bg-red-950/60 px-1 rounded">
                    cd backend &amp;&amp; uvicorn api:app --reload
                  </code>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {data?.isMock && (
          <div className="mb-4 flex items-center gap-3 bg-amber-950/40 border border-amber-800/40 rounded-xl px-4 py-3 text-amber-300/90 text-sm">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>
              <strong>Demo mode</strong> — no trained checkpoint found. Showing illustrative mock predictions.
              Run <code className="font-mono text-xs bg-amber-900/40 px-1 rounded">python train_all.py</code> to train real models.
            </span>
          </div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left column */}
          <div className="space-y-4">
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-5">
              <MoleculeInput
                value={smilesInput}
                onChange={setSmilesInput}
                onSubmit={handleSubmit}
                onRandomize={handleRandomize}
                loading={loading}
              />
              <div className="border-t border-slate-800 pt-4">
                <ExampleMolecules onSelect={handleExampleSelect} />
              </div>
            </div>
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-5">
              <ModelSelector
                model={model}
                dataset={dataset}
                onModelChange={handleModelChange}
                onDatasetChange={handleDatasetChange}
              />
            </div>
          </div>

          {/* Right column */}
          <div className="space-y-4">
            {/* Graph panel */}
            <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-semibold text-slate-400 uppercase tracking-widest">
                  Molecular Graph
                </span>
                <div className="flex rounded-lg overflow-hidden border border-slate-700 text-xs">
                  {(['element', 'importance'] as const).map((mode) => (
                    <button key={mode} onClick={() => setHighlightMode(mode)}
                      className={`px-3 py-1.5 transition ${
                        highlightMode === mode
                          ? 'bg-indigo-600 text-white'
                          : 'bg-slate-800 text-slate-400 hover:text-slate-200'
                      }`}>
                      {mode === 'element' ? 'Element Colors' : 'Importance Heatmap'}
                    </button>
                  ))}
                </div>
              </div>

              {loading ? (
                <GraphSkeleton />
              ) : (
                <MoleculeGraphView graph={graph} highlightMode={highlightMode} width={500} height={400} />
              )}
            </div>

            {/* Property cards */}
            <AnimatePresence mode="wait">
              {loading && (
                <motion.div key="skeleton"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                  className="grid grid-cols-2 gap-3">
                  {[0, 1].map(i => (
                    <div key={i} className="bg-slate-900 border border-slate-800 rounded-xl p-4 animate-pulse">
                      <div className="h-3 bg-slate-800 rounded w-2/3 mb-3" />
                      <div className="h-7 bg-slate-800 rounded w-1/2 mb-3" />
                      <div className="h-1.5 bg-slate-800 rounded" />
                    </div>
                  ))}
                </motion.div>
              )}
              {!loading && data && data.predictions.length > 0 && (
                <motion.div key="results"
                  initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
                  <div className="text-xs font-semibold text-slate-400 uppercase tracking-widest mb-3 px-0.5">
                    Predicted Properties
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {data.predictions.map((p, i) => (
                      <PropertyCard key={p.taskName} prediction={p} index={i} />
                    ))}
                  </div>
                  {data.predictions.some(p => p.confidence != null) && (
                    <div className="mt-3 bg-slate-900 border border-slate-800 rounded-xl p-4">
                      <ConfidenceBar confidence={data.predictions[0].confidence ?? 0.5} />
                    </div>
                  )}
                  <div className="mt-3 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden">
                    <button onClick={() => setShowRaw(v => !v)}
                      className="w-full flex items-center justify-between px-4 py-3 text-sm text-slate-400 hover:text-slate-200 transition">
                      <span>Raw API Output</span>
                      {showRaw ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                    </button>
                    <AnimatePresence>
                      {showRaw && (
                        <motion.div
                          initial={{ height: 0 }} animate={{ height: 'auto' }} exit={{ height: 0 }}
                          className="overflow-hidden">
                          <pre className="px-4 pb-4 text-xs text-slate-400 font-mono overflow-x-auto max-h-56 overflow-y-auto">
                            {JSON.stringify({
                              ...data,
                              graph: `{${data.graph.nodes.length} nodes, ${data.graph.edges.length} edges}`,
                            }, null, 2)}
                          </pre>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </div>
  );
};

const GraphSkeleton: React.FC = () => (
  <div className="h-100 bg-slate-950 rounded-xl border border-slate-800 flex items-center justify-center">
    <div className="flex flex-col items-center gap-4 text-slate-600">
      <div className="relative w-16 h-16">
        <div className="absolute inset-0 rounded-full border-2 border-indigo-800/40 animate-ping" />
        <div className="absolute inset-2 rounded-full border-2 border-indigo-600 border-t-transparent animate-spin" />
        <div className="absolute inset-4.5 rounded-full bg-indigo-900/40" />
      </div>
      <div className="text-center">
        <div className="text-sm text-slate-400">Running GNN inference</div>
        <div className="text-xs text-slate-600 mt-0.5">Building molecular graph…</div>
      </div>
    </div>
  </div>
);
