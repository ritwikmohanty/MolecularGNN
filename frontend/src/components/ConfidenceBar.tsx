import React from 'react';
import { motion } from 'framer-motion';
import { clsx } from 'clsx';

interface Props {
 confidence: number; // 0 to 1
}

export const ConfidenceBar: React.FC<Props> = ({ confidence }) => {
 const pct = Math.round(confidence * 100);
 const colorClass =
 pct >= 75 ? ' '
 : pct >= 50 ? ' '
 : ' ';

 return (
 <div className="flex items-center gap-3">
 <span className="text-xs text-slate-500 w-20 shrink-0">Confidence</span>
 <div className="flex-1 h-1.5 bg-slate-800 overflow-hidden">
 <motion.div
 initial={{ width: 0 }}
 animate={{ width: `${pct}%` }}
 transition={{ duration: 0.7, ease: 'easeOut' }}
 className={clsx('h-full ', colorClass)}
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
