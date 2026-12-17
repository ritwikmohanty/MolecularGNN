import React from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import type { Prediction } from '../types/molecule';

const TOX21_NAMES: Record<string, string> = {
  'NR-AR': 'Androgen receptor',
  'NR-AR-LBD': 'Androgen receptor, ligand-binding domain',
  'NR-AhR': 'Aryl hydrocarbon receptor',
  'NR-Aromatase': 'Aromatase inhibition',
  'NR-ER': 'Estrogen receptor alpha',
  'NR-ER-LBD': 'Estrogen receptor, ligand-binding domain',
  'NR-PPAR-gamma': 'PPAR-gamma',
  'SR-ARE': 'Antioxidant response element',
  'SR-ATAD5': 'ATAD5 (genotoxicity)',
  'SR-HSE': 'Heat shock response',
  'SR-MMP': 'Mitochondrial membrane potential',
  'SR-p53': 'p53 (DNA damage)',
};

const Track: React.FC<{ fraction: number; marks?: number[]; delay?: number; strong?: boolean }> = ({
  fraction,
  marks = [],
  delay = 0,
  strong = true,
}) => {
  const reduce = useReducedMotion();
  const f = Math.max(0, Math.min(1, fraction));
  return (
    <div className="relative h-1.5 w-full rounded-full bg-wash">
      <motion.div
        className={`absolute inset-y-0 left-0 rounded-full ${strong ? 'bg-ink' : 'bg-[#a9adb3]'}`}
        initial={{ width: reduce ? `${f * 100}%` : 0 }}
        animate={{ width: `${f * 100}%` }}
        transition={{ duration: reduce ? 0 : 0.7, delay: reduce ? 0 : delay, ease: [0.25, 1, 0.5, 1] }}
      />
      {marks.map((m) => (
        <span key={m} className="absolute -top-1 h-3.5 w-px bg-rule-strong" style={{ left: `${m * 100}%` }} />
      ))}
    </div>
  );
};

function solubilityPhrase(logS: number, molWeight: number): string {
  const molPerL = 10 ** logS;
  const gPerL = molPerL * molWeight;
  if (gPerL >= 1) return `about ${gPerL >= 100 ? Math.round(gPerL) : gPerL.toPrecision(2)} g per litre of water`;
  const mg = gPerL * 1000;
  if (mg >= 1) return `about ${mg >= 100 ? Math.round(mg) : mg.toPrecision(2)} mg per litre of water`;
  return `under 1 mg per litre of water`;
}

interface Props {
  dataset: string;
  predictions: Prediction[];
  molWeight: number;
}

export const PredictionReadout: React.FC<Props> = ({ dataset, predictions, molWeight }) => {
  if (dataset === 'esol') {
    const p = predictions[0];
    if (!p) return null;
    const [lo, hi] = [-11, 2];
    return (
      <div>
        <div className="text-[14px] text-graphite">Predicted water solubility, log S</div>
        <div className="mt-1 flex items-baseline gap-2">
          <span className="tabular text-[2.75rem] font-medium leading-none tracking-[-0.03em] text-ink">
            {p.value < 0 ? '−' : ''}
            {Math.abs(p.value).toFixed(2)}
          </span>
          <span className="text-[15px] text-graphite">log mol/L</span>
        </div>
        <p className="mt-2 text-[14px] text-graphite">That is {solubilityPhrase(p.value, molWeight)}.</p>
        <div className="mt-6">
          <Track fraction={(p.value - lo) / (hi - lo)} />
          <div className="tabular mt-2 flex justify-between text-[12px] text-mute">
            <span>−11, practically insoluble</span>
            <span>2, freely soluble</span>
          </div>
        </div>
      </div>
    );
  }

  if (dataset === 'bbbp' || dataset === 'hiv') {
    const p = predictions[0];
    if (!p) return null;
    const label =
      dataset === 'bbbp'
        ? 'Probability the molecule crosses the blood-brain barrier'
        : 'Probability the molecule inhibits HIV replication';
    return (
      <div>
        <div className="text-[14px] text-graphite">{label}</div>
        <div className="mt-1 flex items-baseline gap-1">
          <span className="tabular text-[2.75rem] font-medium leading-none tracking-[-0.03em] text-ink">
            {Math.round(p.value * 100)}
          </span>
          <span className="text-[20px] text-graphite">%</span>
        </div>
        <div className="mt-6">
          <Track fraction={p.value} marks={[0.5]} />
          <div className="tabular mt-2 flex justify-between text-[12px] text-mute">
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
          </div>
        </div>
      </div>
    );
  }

  // Tox21: twelve assays.
  const flagged = predictions.filter((p) => p.value >= 0.5).length;
  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="text-[14px] text-graphite">Probability of a positive result in each Tox21 assay</div>
        <div className="text-[13px] text-mute">
          {flagged === 0 ? 'No assay above 50%' : `${flagged} of ${predictions.length} above 50%`}
        </div>
      </div>
      <ul className="mt-4 grid gap-x-10 gap-y-3 md:grid-cols-2">
        {predictions.map((p, i) => (
          <li key={p.taskName} className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1.5">
            <span className="truncate text-[13.5px] text-ink" title={p.taskName}>
              {TOX21_NAMES[p.taskName] ?? p.taskName}
            </span>
            <span className={`tabular text-[13px] ${p.value >= 0.5 ? 'font-semibold text-ink' : 'text-graphite'}`}>
              {Math.round(p.value * 100)}%
            </span>
            <div className="col-span-2">
              <Track fraction={p.value} marks={[0.5]} delay={i * 0.03} strong={p.value >= 0.5} />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
};
