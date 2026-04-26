import React, { useState } from 'react';
import { Info } from 'lucide-react';
import { clsx } from 'clsx';
import { motion } from 'framer-motion';
import type { Prediction } from '../types/molecule';

interface TaskMeta {
  range: [number, number];
  goodRange: [number, number];
  badRange: [number, number];
  description: string;
  higherIsBetter?: boolean;
}

const TASK_META: Record<string, TaskMeta> = {
  log_solubility: {
    range: [-11, 2],
    goodRange: [-2, 2],
    badRange: [-11, -4],
    description: 'Water solubility (log mol/L). Higher values indicate better solubility.',
  },
  BBB_permeability: {
    range: [0, 1],
    goodRange: [0.6, 1],
    badRange: [0, 0.3],
    description: 'Probability of crossing the blood-brain barrier.',
    higherIsBetter: true,
  },
  HIV_active: {
    range: [0, 1],
    goodRange: [0.6, 1],
    badRange: [0, 0.3],
    description: 'Probability of inhibiting HIV replication.',
    higherIsBetter: true,
  },
};

const getToxMeta = (taskName: string): TaskMeta => ({
  range: [0, 1],
  goodRange: [0, 0.3],
  badRange: [0.7, 1],
  description: `Predicted toxicity probability for ${taskName} assay. Lower is safer.`,
  higherIsBetter: false,
});

function getColor(value: number, meta: TaskMeta): string {
  const [lo, hi] = meta.range;
  const norm = (value - lo) / (hi - lo);
  const inGood = value >= meta.goodRange[0] && value <= meta.goodRange[1];
  const inBad = value >= meta.badRange[0] && value <= meta.badRange[1];
  if (inGood) return 'text-emerald-400';
  if (inBad) return 'text-red-400';
  return 'text-yellow-400';
}

function getBarColor(value: number, meta: TaskMeta): string {
  const inGood = value >= meta.goodRange[0] && value <= meta.goodRange[1];
  const inBad = value >= meta.badRange[0] && value <= meta.badRange[1];
  if (inGood) return 'bg-emerald-500';
  if (inBad) return 'bg-red-500';
  return 'bg-yellow-500';
}

function getBarWidth(value: number, meta: TaskMeta): number {
  const [lo, hi] = meta.range;
  return Math.max(2, Math.min(100, ((value - lo) / (hi - lo)) * 100));
}

interface Props {
  prediction: Prediction;
  index: number;
}

export const PropertyCard: React.FC<Props> = ({ prediction, index }) => {
  const [showTooltip, setShowTooltip] = useState(false);
  const meta = TASK_META[prediction.taskName] ?? getToxMeta(prediction.taskName);
  const colorClass = getColor(prediction.value, meta);
  const barColorClass = getBarColor(prediction.value, meta);
  const barWidth = getBarWidth(prediction.value, meta);

  const displayValue =
    prediction.unit === 'probability' || prediction.unit === 'log mol/L'
      ? prediction.value.toFixed(3)
      : prediction.value.toFixed(4);

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: index * 0.06 }}
      className="bg-slate-900 border border-slate-800 rounded-xl p-4"
    >
      <div className="flex items-start justify-between mb-2">
        <div>
          <div className="text-xs text-slate-500 uppercase tracking-wider font-medium">
            {prediction.taskName.replace(/_/g, ' ').replace(/-/g, ' ')}
          </div>
          <div className={clsx('text-2xl font-bold font-mono mt-0.5', colorClass)}>
            {displayValue}
            {prediction.unit && (
              <span className="text-sm font-normal text-slate-500 ml-1">{prediction.unit}</span>
            )}
          </div>
        </div>
        <div className="relative">
          <button
            onMouseEnter={() => setShowTooltip(true)}
            onMouseLeave={() => setShowTooltip(false)}
            className="text-slate-600 hover:text-slate-400 transition mt-0.5"
          >
            <Info className="w-4 h-4" />
          </button>
          {showTooltip && (
            <div className="absolute right-0 top-6 w-56 bg-slate-800 border border-slate-700 rounded-lg p-3 text-xs text-slate-300 z-10 shadow-xl">
              {meta.description}
            </div>
          )}
        </div>
      </div>

      <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${barWidth}%` }}
          transition={{ duration: 0.6, ease: 'easeOut', delay: index * 0.06 + 0.1 }}
          className={clsx('h-full rounded-full', barColorClass)}
        />
      </div>
      <div className="flex justify-between text-xs text-slate-600 mt-1">
        <span>{meta.range[0]}</span>
        <span>{meta.range[1]}</span>
      </div>
    </motion.div>
  );
};
