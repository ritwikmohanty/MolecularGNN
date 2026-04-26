import React from 'react';
import { motion } from 'framer-motion';
import { clsx } from 'clsx';

interface Props {
  confidence: number; // 0–1
}

export const ConfidenceBar: React.FC<Props> = ({ confidence }) => {
  const pct = Math.round(confidence * 100);
  const colorClass =
    pct >= 75 ? 'from-emerald-500 to-cyan-500'
    : pct >= 50 ? 'from-blue-500 to-indigo-500'
    : 'from-yellow-500 to-orange-500';

  return (
    <div className="flex items-center gap-3">
      <span className="text-xs text-slate-500 w-20 shrink-0">Confidence</span>
      <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.7, ease: 'easeOut' }}
          className={clsx('h-full rounded-full bg-gradient-to-r', colorClass)}
        />
      </div>
      <span className={clsx('text-xs font-mono font-medium w-8 text-right',
        pct >= 75 ? 'text-emerald-400' : pct >= 50 ? 'text-blue-400' : 'text-yellow-400'
      )}>
        {pct}%
      </span>
    </div>
  );
};
