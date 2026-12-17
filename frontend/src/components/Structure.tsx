import React, { useMemo, useState } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import type { MoleculeGraph } from '../types/molecule';
import {
  ELEMENT_NAMES,
  elementColor,
  importanceColor,
  layoutMolecule,
  textOn,
  type PlacedAtom,
} from '../lib/chem';

export type StructureMode = 'element' | 'importance' | 'field';

interface Props {
  graph: MoleculeGraph;
  mode: StructureMode;
  width?: number;
  height?: number;
  maxBond?: number;
  /** Field mode: hop distance of every atom from the focus atom. */
  distances?: Map<number, number>;
  /** Field mode: how many message-passing layers have run. */
  layer?: number;
  focus?: number;
  onAtomSelect?: (id: number) => void;
  /** Accessible name for the whole figure. */
  label: string;
  className?: string;
}

const INK = '#1b1d20';
const BOND = '#3a3d42';
const FADED = '#c3c6c0';

export const Structure: React.FC<Props> = ({
  graph,
  mode,
  width = 560,
  height = 420,
  maxBond,
  distances,
  layer = 0,
  focus,
  onAtomSelect,
  label,
  className,
}) => {
  const reduce = useReducedMotion();
  const layout = useMemo(() => layoutMolecule(graph, { width, height, maxBond }), [graph, width, height, maxBond]);
  const atomById = useMemo(() => new Map(layout.atoms.map((a) => [a.node.id, a])), [layout]);
  const [hover, setHover] = useState<PlacedAtom | null>(null);

  const reached = (id: number) => mode !== 'field' || (distances?.get(id) ?? Infinity) <= layer;
  const ease = { duration: reduce ? 0 : 0.45, ease: [0.25, 1, 0.5, 1] as const };

  const atomFill = (a: PlacedAtom) => {
    if (mode === 'importance') return importanceColor(a.node.importance);
    if (mode === 'field' && !reached(a.node.id)) return '#ffffff';
    return elementColor(a.node.element);
  };

  // Field mode: messages flowing one hop inward on the bonds that just joined the receptive field.
  const pulses =
    mode === 'field' && distances && layer > 0 && !reduce
      ? layout.bonds.flatMap((b) => {
          const ds = distances.get(b.source);
          const dt = distances.get(b.target);
          if (ds === layer && dt === layer - 1) return [{ b, from: b.source, to: b.target }];
          if (dt === layer && ds === layer - 1) return [{ b, from: b.target, to: b.source }];
          return [];
        })
      : [];

  return (
    <div className={`relative ${className ?? ''}`}>
      <svg viewBox={`0 0 ${width} ${height}`} className="block h-auto w-full" role="img" aria-label={label}>
        <g>
          {layout.bonds.map((b) => {
            const on = reached(b.source) && reached(b.target);
            const strokeWidth = mode === 'importance' ? 1.2 + b.importance * 2.6 : 1.7;
            const opacity = mode === 'importance' ? 0.35 + b.importance * 0.65 : 1;
            return (
              <g key={b.key}>
                {b.lines.map((l, i) => (
                  <motion.line
                    key={i}
                    x1={l.x1}
                    y1={l.y1}
                    x2={l.x2}
                    y2={l.y2}
                    strokeLinecap="round"
                    strokeDasharray={l.dashed ? '3 4' : undefined}
                    initial={false}
                    animate={{ stroke: on ? BOND : FADED, strokeWidth: i === 0 ? strokeWidth : 1.4, opacity }}
                    transition={ease}
                  />
                ))}
              </g>
            );
          })}
        </g>

        {pulses.map(({ b, from, to }) => {
          const p = atomById.get(from) as PlacedAtom;
          const q = atomById.get(to) as PlacedAtom;
          return (
            <motion.circle
              key={`${layer}-${b.key}-${from}`}
              r={3.6}
              fill={INK}
              initial={{ cx: p.x, cy: p.y, opacity: 0 }}
              animate={{ cx: q.x, cy: q.y, opacity: [0, 1, 1, 0] }}
              transition={{ duration: 0.9, ease: 'easeInOut', times: [0, 0.15, 0.8, 1] }}
            />
          );
        })}

        <g>
          {layout.atoms.map((a) => {
            const on = reached(a.node.id);
            const fill = atomFill(a);
            const isFocus = mode === 'field' && focus === a.node.id;
            const r = mode === 'importance' ? (a.labelled ? a.r : Math.max(a.r, 7.5)) : a.r;
            const showLabel = a.labelled;
            const interactive = Boolean(onAtomSelect);
            return (
              <g
                key={a.node.id}
                transform={`translate(${a.x},${a.y})`}
                tabIndex={0}
                role={interactive ? 'button' : undefined}
                aria-label={`${ELEMENT_NAMES[a.node.element] ?? a.node.element} atom ${a.node.id}${
                  mode === 'importance' ? `, importance ${a.node.importance.toFixed(2)}` : ''
                }`}
                className={`outline-none ${interactive ? 'cursor-pointer' : 'cursor-default'}`}
                onMouseEnter={() => setHover(a)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(a)}
                onBlur={() => setHover(null)}
                onClick={() => onAtomSelect?.(a.node.id)}
                onKeyDown={(e) => {
                  if (interactive && (e.key === 'Enter' || e.key === ' ')) {
                    e.preventDefault();
                    onAtomSelect?.(a.node.id);
                  }
                }}
              >
                {/* generous hit target */}
                <circle r={Math.max(r + 8, 14)} fill="transparent" />
                {isFocus && (
                  <motion.circle
                    r={r + 6}
                    fill="none"
                    stroke={INK}
                    strokeWidth={1.5}
                    initial={reduce ? false : { scale: 0.6, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    transition={ease}
                  />
                )}
                {hover?.node.id === a.node.id && !isFocus && (
                  <circle r={r + 5} fill="none" stroke={INK} strokeWidth={1} strokeDasharray="2 3" />
                )}
                <motion.circle
                  r={r}
                  initial={false}
                  animate={{ fill, stroke: on ? 'rgba(255,255,255,0)' : FADED }}
                  strokeWidth={1.5}
                  transition={ease}
                />
                {showLabel && (
                  <motion.text
                    textAnchor="middle"
                    dominantBaseline="central"
                    fontSize={a.node.element.length > 1 ? 9.5 : 11}
                    fontWeight={600}
                    initial={false}
                    animate={{ fill: on ? textOn(fill) : FADED }}
                    transition={ease}
                    pointerEvents="none"
                    style={{ fontFamily: 'var(--font-sans)' }}
                  >
                    {a.node.element}
                    {a.node.formalCharge !== 0 && (
                      <tspan dy={-5} fontSize={8}>
                        {a.node.formalCharge > 0 ? '+' : '−'}
                      </tspan>
                    )}
                  </motion.text>
                )}
              </g>
            );
          })}
        </g>
      </svg>

      {hover && (
        <div
          className="pointer-events-none absolute z-10 w-max max-w-[220px] -translate-x-1/2 rounded-lg border border-rule bg-plate px-3 py-2 text-[13px] leading-snug shadow-[0_6px_24px_-8px_rgba(27,29,32,0.25)]"
          style={{ left: `${(hover.x / width) * 100}%`, top: `calc(${(hover.y / height) * 100}% + ${hover.r + 10}px)` }}
        >
          <div className="font-semibold text-ink">
            {ELEMENT_NAMES[hover.node.element] ?? hover.node.element}
            <span className="ml-1.5 font-normal text-mute">#{hover.node.id}</span>
          </div>
          <div className="mt-0.5 text-graphite">
            {[
              hover.node.isAromatic ? 'aromatic' : hover.node.isInRing ? 'in a ring' : 'acyclic',
              typeof hover.node.numHs === 'number' ? `${hover.node.numHs} H` : null,
              hover.node.formalCharge ? `charge ${hover.node.formalCharge > 0 ? '+' : ''}${hover.node.formalCharge}` : null,
            ]
              .filter(Boolean)
              .join(', ')}
          </div>
          {mode === 'importance' && (
            <div className="tabular mt-1 text-ink">Importance {hover.node.importance.toFixed(3)}</div>
          )}
          {mode === 'field' && distances && (
            <div className="mt-1 text-ink">
              {hover.node.id === focus
                ? 'Selected atom'
                : `${distances.get(hover.node.id)} bond${distances.get(hover.node.id) === 1 ? '' : 's'} from the selected atom`}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
