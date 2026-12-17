import React, { useState } from 'react';
import { extent } from 'd3-array';
import { scaleLinear } from 'd3-scale';
import { useWidth } from '../hooks/useWidth';
import {
  BASE_ROWS,
  DATASETS,
  descriptorRow,
  formatCell,
  leads,
  shortLabel,
  type Cell,
} from '../lib/results';

const INK = '#1b1d20';
const OTHER = '#8f939a';
const ROW_H = 34;

interface PanelRow {
  model: string;
  isOurs: boolean;
  base?: Cell;
  desc?: Cell;
}

interface PanelProps {
  title: string;
  note: string;
  rows: PanelRow[];
  datasetKey: string;
  showDescriptors?: boolean;
}

const Panel: React.FC<PanelProps> = ({ title, note, rows, datasetKey, showDescriptors }) => {
  const [ref, width] = useWidth<HTMLDivElement>(480);
  const [hover, setHover] = useState<string | null>(null);

  const narrow = width < 440;
  const labelW = narrow ? 118 : 140;
  const valueW = narrow ? 0 : showDescriptors ? 132 : 118;
  const plotW = Math.max(80, width - labelW - valueW - (narrow ? 8 : 24));

  const values = rows.flatMap((r) =>
    [r.base, showDescriptors ? r.desc : undefined]
      .filter((c): c is Cell => !!c)
      .flatMap((c) => [c.mean - c.std, c.mean + c.std]),
  );
  const [lo, hi] = extent(values) as [number, number];
  const pad = (hi - lo) * 0.12 || 0.02;
  const x = scaleLinear().domain([lo - pad, hi + pad]).nice(4).range([8, plotW - 8]);
  const ticks = x.ticks(4);

  return (
    <div className="min-w-0">
      <div className="flex items-baseline justify-between gap-3">
        <h3 className="text-[15px] font-semibold text-ink">{title}</h3>
        <span className="text-[13px] text-mute">{note}</span>
      </div>

      <div ref={ref} className="mt-3">
        {rows.map((r) => {
          const best = leads(r.base, datasetKey);
          const active = hover === r.model;
          return (
            <div
              key={r.model}
              className={`relative flex items-center rounded-md transition-colors ${active ? 'bg-wash' : ''}`}
              style={{ height: ROW_H }}
              onMouseEnter={() => setHover(r.model)}
              onMouseLeave={() => setHover(null)}
            >
              <div
                className={`shrink-0 truncate pl-2 text-[13.5px] ${r.isOurs ? 'font-semibold text-ink' : 'text-graphite'}`}
                style={{ width: labelW }}
              >
                {narrow && r.isOurs ? 'Ours' : shortLabel(r.model)}
              </div>
              <svg width={plotW} height={ROW_H} className="shrink-0 overflow-visible" aria-hidden="true">
                {ticks.map((t) => (
                  <line key={t} x1={x(t)} x2={x(t)} y1={0} y2={ROW_H} stroke="#e4e6e1" />
                ))}
                {showDescriptors && r.base && r.desc && (
                  <line x1={x(r.base.mean)} x2={x(r.desc.mean)} y1={ROW_H / 2} y2={ROW_H / 2} stroke={r.isOurs ? INK : OTHER} strokeWidth={1.5} />
                )}
                {[r.base, showDescriptors ? r.desc : undefined].map((c, i) =>
                  c ? (
                    <g key={i}>
                      <line
                        x1={x(c.mean - c.std)}
                        x2={x(c.mean + c.std)}
                        y1={ROW_H / 2}
                        y2={ROW_H / 2}
                        stroke={r.isOurs ? INK : OTHER}
                        strokeWidth={3}
                        strokeLinecap="round"
                        opacity={0.28}
                      />
                      <circle
                        cx={x(c.mean)}
                        cy={ROW_H / 2}
                        r={5}
                        fill={i === 0 && showDescriptors ? '#ffffff' : r.isOurs ? INK : OTHER}
                        stroke={r.isOurs ? INK : OTHER}
                        strokeWidth={1.75}
                      />
                    </g>
                  ) : null,
                )}
              </svg>
              {!narrow && (
                <div className="tabular ml-auto shrink-0 pr-2 text-right text-[13px]" style={{ width: valueW }}>
                  {showDescriptors ? (
                    <>
                      <span className="text-graphite">{r.base?.mean.toFixed(3) ?? 'n/a'}</span>
                      <span className="text-mute"> to </span>
                      <span className="font-semibold text-ink">{r.desc?.mean.toFixed(3) ?? 'n/a'}</span>
                    </>
                  ) : (
                    <>
                      <span className={best ? 'font-semibold text-ink' : 'text-graphite'}>{r.base?.mean.toFixed(3) ?? 'n/a'}</span>
                      <span className="text-mute"> ± {r.base?.std.toFixed(3)}</span>
                    </>
                  )}
                </div>
              )}

              {active && (
                <div
                  role="tooltip"
                  className="tabular pointer-events-none absolute bottom-full z-10 mb-1 w-max rounded-lg border border-rule bg-plate px-3 py-2 text-[12.5px] leading-snug shadow-[0_6px_24px_-8px_rgba(27,29,32,0.25)]"
                  style={{ left: labelW + x((r.desc && showDescriptors ? r.desc : r.base)?.mean ?? 0) - 40 }}
                >
                  <div className="font-semibold text-ink">{shortLabel(r.model)}</div>
                  <div className="text-graphite">
                    Graph only: {formatCell(r.base)} ({r.base?.n ?? 0} seeds)
                  </div>
                  {showDescriptors && (
                    <div className="text-graphite">
                      With descriptors: {formatCell(r.desc)} ({r.desc?.n ?? 0} seeds)
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}

        <svg width={plotW + labelW} height={22} className="block overflow-visible" aria-hidden="true">
          <g transform={`translate(${labelW},0)`}>
            <line x1={0} x2={plotW} y1={2} y2={2} stroke="#c3c6c0" />
            {ticks.map((t) => (
              <text key={t} x={x(t)} y={17} textAnchor="middle" fontSize={11.5} fill="#858990" className="tabular">
                {t.toFixed(2)}
              </text>
            ))}
          </g>
        </svg>
      </div>
    </div>
  );
};

/** Three small multiples: ESOL as a dumbbell (graph only vs + descriptors), BBBP and Tox21 as dot + spread. */
export const ResultsFigure: React.FC = () => {
  const rows: PanelRow[] = BASE_ROWS.map((r) => ({
    model: r.model,
    isOurs: r.isOurs,
    base: r.cells.esol,
    desc: descriptorRow(r.model)?.cells.esol,
  }));
  const ds = (k: string) => DATASETS.find((d) => d.key === k);

  return (
    <div>
      <div className="mb-6 flex flex-wrap items-center gap-x-5 gap-y-2 text-[13px] text-graphite">
        <span className="inline-flex items-center gap-2">
          <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="#fff" stroke={INK} strokeWidth="1.6" /></svg>
          Graph features only
        </span>
        <span className="inline-flex items-center gap-2">
          <svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="5" fill={INK} /></svg>
          Plus 10 RDKit descriptors (ESOL)
        </span>
        <span className="inline-flex items-center gap-2">
          <svg width="22" height="12" aria-hidden="true"><line x1="2" x2="20" y1="6" y2="6" stroke={INK} strokeWidth="3" strokeLinecap="round" opacity="0.28" /></svg>
          ±1 standard deviation over 3 seeds
        </span>
      </div>

      <div className="grid gap-y-10">
        <div>
          <Panel
            title="ESOL solubility"
            note="RMSE in log mol/L, lower is better"
            datasetKey="esol"
            rows={rows}
            showDescriptors
          />
        </div>
        {(['bbbp', 'tox21'] as const).map((k) => (
          <Panel
            key={k}
            title={k === 'bbbp' ? 'BBBP permeability' : 'Tox21 toxicity'}
            note={`${ds(k)?.metric ?? 'ROC-AUC'}, higher is better`}
            datasetKey={k}
            rows={BASE_ROWS.map((r) => ({ model: r.model, isOurs: r.isOurs, base: r.cells[k] }))}
          />
        ))}
      </div>
    </div>
  );
};
