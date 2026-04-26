import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Brain, Microscope, Layers, ArrowRight, } from 'lucide-react';
import { MoleculeGraphView } from '../components/MoleculeGraph';
import { PropertyCard } from '../components/PropertyCard';

const CAFFEINE_GRAPH = {
  nodes: [
    { id: 0, element: 'C', atomicNumber: 6, isAromatic: true, isInRing: true, formalCharge: 0, importance: 0.45 },
    { id: 1, element: 'N', atomicNumber: 7, isAromatic: true, isInRing: true, formalCharge: 0, importance: 0.72 },
    { id: 2, element: 'C', atomicNumber: 6, isAromatic: true, isInRing: true, formalCharge: 0, importance: 0.35 },
    { id: 3, element: 'N', atomicNumber: 7, isAromatic: true, isInRing: true, formalCharge: 0, importance: 0.68 },
    { id: 4, element: 'C', atomicNumber: 6, isAromatic: true, isInRing: true, formalCharge: 0, importance: 0.42 },
    { id: 5, element: 'C', atomicNumber: 6, isAromatic: false, isInRing: true, formalCharge: 0, importance: 0.28 },
    { id: 6, element: 'O', atomicNumber: 8, isAromatic: false, isInRing: false, formalCharge: 0, importance: 0.82 },
    { id: 7, element: 'N', atomicNumber: 7, isAromatic: false, isInRing: true, formalCharge: 0, importance: 0.61 },
    { id: 8, element: 'C', atomicNumber: 6, isAromatic: false, isInRing: true, formalCharge: 0, importance: 0.38 },
    { id: 9, element: 'O', atomicNumber: 8, isAromatic: false, isInRing: false, formalCharge: 0, importance: 0.79 },
    { id: 10, element: 'N', atomicNumber: 7, isAromatic: false, isInRing: true, formalCharge: 0, importance: 0.55 },
    { id: 11, element: 'C', atomicNumber: 6, isAromatic: false, isInRing: false, formalCharge: 0, importance: 0.15 },
    { id: 12, element: 'C', atomicNumber: 6, isAromatic: false, isInRing: false, formalCharge: 0, importance: 0.12 },
    { id: 13, element: 'C', atomicNumber: 6, isAromatic: false, isInRing: false, formalCharge: 0, importance: 0.18 },
  ],
  edges: [
    { source: 0, target: 1, bondType: 'aromatic' as const, importance: 0.55 },
    { source: 1, target: 2, bondType: 'aromatic' as const, importance: 0.60 },
    { source: 2, target: 3, bondType: 'aromatic' as const, importance: 0.58 },
    { source: 3, target: 4, bondType: 'aromatic' as const, importance: 0.52 },
    { source: 4, target: 0, bondType: 'aromatic' as const, importance: 0.48 },
    { source: 4, target: 5, bondType: 'single' as const, importance: 0.35 },
    { source: 5, target: 6, bondType: 'double' as const, importance: 0.75 },
    { source: 5, target: 7, bondType: 'single' as const, importance: 0.42 },
    { source: 7, target: 8, bondType: 'single' as const, importance: 0.38 },
    { source: 8, target: 9, bondType: 'double' as const, importance: 0.71 },
    { source: 8, target: 10, bondType: 'single' as const, importance: 0.44 },
    { source: 10, target: 3, bondType: 'single' as const, importance: 0.50 },
    { source: 1, target: 11, bondType: 'single' as const, importance: 0.20 },
    { source: 7, target: 12, bondType: 'single' as const, importance: 0.18 },
    { source: 10, target: 13, bondType: 'single' as const, importance: 0.15 },
  ],
};

const DEMO_PREDICTION = {
  taskName: 'log_solubility',
  value: -1.74,
  unit: 'log mol/L',
  confidence: 0.87,
};

const features = [
  {
    icon: <Brain className="w-6 h-6 text-indigo-400" />,
    title: 'Graph Neural Network',
    desc: 'Our EdgeAwareAttentiveGNN processes molecules as graphs — atoms as nodes, bonds as edges — learning molecular representations directly from structure.',
  },
  {
    icon: <Microscope className="w-6 h-6 text-emerald-400" />,
    title: 'Explainability',
    desc: 'GNNExplainer and attention weights identify which atoms and bonds drive each prediction, making model decisions transparent and interpretable.',
  },
  {
    icon: <Layers className="w-6 h-6 text-cyan-400" />,
    title: 'Multi-task Learning',
    desc: 'A single GNN backbone simultaneously predicts solubility, BBB permeability, toxicity across 12 assays, and HIV inhibition.',
  },
];

export const Home: React.FC = () => {
  return (
    <div className="min-h-screen bg-slate-950">
      {/* Hero */}
      <section className="hero-grid relative px-4 py-24 text-center overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-b from-indigo-950/20 to-transparent pointer-events-none" />
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="relative max-w-3xl mx-auto"
        >
          <div className="inline-flex items-center gap-2 bg-indigo-950/60 border border-indigo-800/50 rounded-full px-4 py-1.5 text-xs text-indigo-300 mb-6">
            <span className="w-1.5 h-1.5 bg-indigo-400 rounded-full animate-pulse" />
            Deep Learning · Drug Discovery · GNNs
          </div>
          <h1 className="text-5xl sm:text-6xl font-extrabold text-white leading-tight mb-5">
            Predict Molecular{' '}
            <span className="text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 to-cyan-400">
              Properties
            </span>{' '}
            with GNNs
          </h1>
          <p className="text-lg text-slate-400 mb-8 max-w-2xl mx-auto">
            Graph Neural Networks treat molecules as graphs to predict toxicity, solubility, and
            drug-likeness — directly from chemical structure, no hand-crafted features needed.
          </p>
          <div className="flex flex-col sm:flex-row gap-3 justify-center">
            <Link
              to="/predict"
              className="inline-flex items-center gap-2 px-6 py-3 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl font-medium transition"
            >
              Try It Live
              <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/about"
              className="inline-flex items-center gap-2 px-6 py-3 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-xl font-medium transition"
            >
              Architecture & Results
            </Link>
          </div>
        </motion.div>
      </section>

      {/* Feature cards */}
      <section className="px-4 py-16 max-w-5xl mx-auto">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {features.map((f, i) => (
            <motion.div
              key={f.title}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.15 + i * 0.1 }}
              className="bg-slate-900 border border-slate-800 rounded-2xl p-6"
            >
              <div className="mb-3">{f.icon}</div>
              <h3 className="text-lg font-semibold text-white mb-2">{f.title}</h3>
              <p className="text-slate-400 text-sm leading-relaxed">{f.desc}</p>
            </motion.div>
          ))}
        </div>
      </section>

      {/* Demo section */}
      <section className="px-4 py-12 max-w-5xl mx-auto">
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
          <h2 className="text-xl font-bold text-white mb-1">Live Demo: Caffeine</h2>
          <p className="text-slate-400 text-sm mb-6">
            Caffeine (C₈H₁₀N₄O₂) visualized as a molecular graph with importance heatmap. The
            two carbonyl oxygens (red) have the highest importance for solubility prediction.
          </p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 items-center">
            <MoleculeGraphView
              graph={CAFFEINE_GRAPH}
              highlightMode="importance"
              width={440}
              height={320}
            />
            <div className="space-y-4">
              <PropertyCard prediction={DEMO_PREDICTION} index={0} />
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-sm text-slate-400 space-y-2">
                <div className="flex justify-between">
                  <span>Molecule</span>
                  <span className="text-slate-200 font-medium">Caffeine</span>
                </div>
                <div className="flex justify-between">
                  <span>Formula</span>
                  <span className="font-mono text-slate-200">C₈H₁₀N₄O₂</span>
                </div>
                <div className="flex justify-between">
                  <span>MW</span>
                  <span className="text-slate-200">194.19 g/mol</span>
                </div>
                <div className="flex justify-between">
                  <span>Model</span>
                  <span className="text-indigo-400">EdgeAwareAttentiveGNN</span>
                </div>
              </div>
              <Link
                to="/predict"
                className="flex items-center justify-center gap-2 w-full px-4 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-xl text-sm font-medium transition"
              >
                Try with your own molecule
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>
        </div>
      </section>

      <footer className="px-4 py-8 text-center text-slate-600 text-sm border-t border-slate-900">
        GNN for Molecular Property Prediction · Deep Learning Mini Project
      </footer>
    </div>
  );
};
