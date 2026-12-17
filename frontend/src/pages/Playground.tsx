import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertTriangle, Check, ChevronDown, Loader2, X } from 'lucide-react';
import { Structure } from '../components/Structure';
import { Segmented } from '../components/Segmented';
import { PredictionReadout } from '../components/PredictionReadout';
import { usePrediction } from '../hooks/usePrediction';
import { getModels, validateSmiles } from '../api/client';
import { EXAMPLES } from '../data/examples';
import { ELEMENT_NAMES, IMPORTANCE_STOPS, elementColor, prettyFormula } from '../lib/chem';
import type { PredictionRequest, ValidationResponse } from '../types/molecule';

type Model = PredictionRequest['model'];
type Dataset = PredictionRequest['dataset'];

const MODELS: { value: Model; label: string; desc: string }[] = [
  { value: 'proposed', label: 'EdgeAware GNN', desc: 'Bond features in every message, mean + attention readout' },
  { value: 'gcn', label: 'GCN', desc: 'Graph convolution, ignores bond features' },
  { value: 'gat', label: 'GAT', desc: 'Attention over neighbours, ignores bond features' },
  { value: 'mpnn', label: 'MPNN', desc: 'Edge network turns each bond into a weight matrix' },
];

const DATASETS: { value: Dataset; label: string; hint: string }[] = [
  { value: 'esol', label: 'ESOL', hint: 'Water solubility, regression' },
  { value: 'bbbp', label: 'BBBP', hint: 'Blood-brain barrier permeability' },
  { value: 'tox21', label: 'Tox21', hint: 'Twelve toxicity assays' },
  { value: 'hiv', label: 'HIV', hint: 'HIV replication inhibition' },
];

const isModel = (v: string | null): v is Model => MODELS.some((m) => m.value === v);
const isDataset = (v: string | null): v is Dataset => DATASETS.some((d) => d.value === v);

function useValidation(smiles: string) {
  const s = smiles.trim();
  // The result is stored with the string it answers, so a stale answer is never shown.
  const [checked, setChecked] = useState<{ smiles: string; result: ValidationResponse } | null>(null);
  useEffect(() => {
    if (!s) return;
    let live = true;
    const t = setTimeout(async () => {
      let result: ValidationResponse;
      try {
        result = await validateSmiles(s);
      } catch {
        result = { valid: false, error: 'Cannot check this SMILES: the API is not reachable.' };
      }
      if (live) setChecked({ smiles: s, result });
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [s]);
  const current = s && checked?.smiles === s ? checked.result : null;
  return { result: current, pending: Boolean(s) && !current };
}

const FieldLabel: React.FC<{ htmlFor?: string; children: React.ReactNode; id?: string }> = ({ htmlFor, children, id }) => (
  <label htmlFor={htmlFor} id={id} className="block text-[13px] font-medium text-ink">
    {children}
  </label>
);

export const Playground: React.FC = () => {
  const [params, setParams] = useSearchParams();
  const [smiles, setSmiles] = useState(params.get('smiles') ?? '');
  const [model, setModel] = useState<Model>(isModel(params.get('model')) ? (params.get('model') as Model) : 'proposed');
  const [dataset, setDataset] = useState<Dataset>(isDataset(params.get('task')) ? (params.get('task') as Dataset) : 'esol');
  const [view, setView] = useState<'element' | 'importance'>('element');
  const [showRaw, setShowRaw] = useState(false);

  const { status, data, request, error, predict } = usePrediction();
  const { result: validation, pending: validating } = useValidation(smiles);

  const run = useCallback(
    (s: string, m: Model = model, d: Dataset = dataset) => {
      const clean = s.trim();
      if (!clean) return;
      predict({ smiles: clean, model: m, dataset: d });
      setParams({ smiles: clean, model: m, task: d }, { replace: true });
    },
    [predict, model, dataset, setParams],
  );

  // A SMILES in the URL (from the landing page or a shared link) runs on arrival.
  const ranInitial = useRef(false);
  useEffect(() => {
    if (ranInitial.current) return;
    ranInitial.current = true;
    const s = params.get('smiles');
    if (s) run(s);
  }, [params, run]);

  // Which model/task pairs have a trained checkpoint, so the controls can say so
  // before a prediction comes back as placeholders.
  const [trained, setTrained] = useState<Set<string> | null>(null);
  useEffect(() => {
    let live = true;
    getModels()
      .then((list) => {
        if (live) setTrained(new Set(list.filter((m) => m.available).map((m) => `${m.model}:${m.dataset}`)));
      })
      .catch(() => {
        if (live) setTrained(null);
      });
    return () => {
      live = false;
    };
  }, []);
  const isTrained = (m: Model, d: Dataset) => trained === null || trained.has(`${m}:${d}`);

  const choose = <T,>(setter: (v: T) => void, key: 'model' | 'dataset') => (v: T) => {
    setter(v);
    if (data && request) run(request.smiles, key === 'model' ? (v as Model) : model, key === 'dataset' ? (v as Dataset) : dataset);
  };

  const loading = status === 'loading';
  const canPredict = validation?.valid === true && !loading;
  const exampleName = data ? EXAMPLES.find((e) => e.smiles === request?.smiles)?.name : undefined;
  const elements = useMemo(
    () => (data ? [...new Set(data.graph.nodes.map((n) => n.element))].sort((a, b) => (a === 'C' ? -1 : b === 'C' ? 1 : a.localeCompare(b))) : []),
    [data],
  );

  return (
    <main className="mx-auto w-full max-w-[1200px] px-5 pb-20 pt-10 sm:px-8">
      <div className="mb-8">
        <h1 className="text-[2rem] font-medium tracking-[-0.03em] text-ink sm:text-[2.5rem]">Playground</h1>
        <p className="mt-2 max-w-[60ch] text-[16px] text-graphite">
          Paste a SMILES string or pick an example. The API draws the molecule, runs the selected model and returns a
          score for every atom.
        </p>
      </div>

      <div className="grid items-start gap-6 lg:grid-cols-[340px_minmax(0,1fr)] lg:gap-8">
        {/* Controls */}
        <aside className="space-y-7 rounded-[20px] border border-rule bg-plate p-5 lg:sticky lg:top-20">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (canPredict) run(validation?.canonicalSmiles ?? smiles);
            }}
          >
            <FieldLabel htmlFor="smiles">SMILES</FieldLabel>
            <div className="mt-2 flex items-center rounded-xl border border-rule-strong bg-plate pr-2 transition-shadow focus-within:border-ink focus-within:shadow-[0_0_0_3px_rgba(27,29,32,0.08)]">
              <input
                id="smiles"
                value={smiles}
                onChange={(e) => setSmiles(e.target.value)}
                placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O"
                spellCheck={false}
                autoComplete="off"
                aria-describedby="smiles-status"
                aria-invalid={validation?.valid === false}
                className="min-w-0 flex-1 bg-transparent px-3 py-2.5 font-mono text-[13.5px] text-ink placeholder:text-mute focus:outline-none"
              />
              {smiles && (
                <button
                  type="button"
                  onClick={() => setSmiles('')}
                  aria-label="Clear SMILES"
                  className="rounded-md p-1 text-mute transition-colors hover:bg-wash hover:text-ink"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            <div id="smiles-status" className="mt-2 min-h-[20px] text-[13px]" aria-live="polite">
              {validating ? (
                <span className="inline-flex items-center gap-1.5 text-mute">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" /> Checking
                </span>
              ) : validation?.valid ? (
                <span className="inline-flex items-center gap-1.5 text-graphite">
                  <Check className="h-3.5 w-3.5 text-ink" aria-hidden="true" />
                  <span className="text-ink">{prettyFormula(validation.molFormula ?? '')}</span>
                  <span className="tabular">{validation.molWeight?.toFixed(1)} g/mol</span>
                </span>
              ) : validation && !validation.valid ? (
                <span className="text-error">{validation.error ?? 'RDKit could not parse this SMILES.'}</span>
              ) : null}
            </div>

            <button
              type="submit"
              disabled={!canPredict}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-ink px-4 py-2.5 text-[14px] font-medium text-paper transition-colors hover:bg-[#33363b] disabled:cursor-not-allowed disabled:bg-[#b9bcc1]"
            >
              {loading && <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />}
              {loading ? 'Predicting' : 'Predict'}
            </button>
          </form>

          <div>
            <FieldLabel id="examples-label">Examples</FieldLabel>
            <div role="group" aria-labelledby="examples-label" className="mt-2 flex flex-wrap gap-1.5">
              {EXAMPLES.map((ex) => {
                const active = request?.smiles === ex.smiles;
                return (
                  <button
                    key={ex.name}
                    type="button"
                    title={prettyFormula(ex.formula)}
                    onClick={() => {
                      setSmiles(ex.smiles);
                      run(ex.smiles);
                    }}
                    className={`rounded-full border px-3 py-1 text-[13px] transition-colors ${
                      active ? 'border-ink bg-ink text-paper' : 'border-rule text-graphite hover:border-rule-strong hover:text-ink'
                    }`}
                  >
                    {ex.name}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <FieldLabel id="task-label">Task</FieldLabel>
            <Segmented
              label="Task"
              options={DATASETS}
              value={dataset}
              onChange={choose(setDataset, 'dataset')}
              size="sm"
              className="mt-2 flex w-full"
            />
            <p className="mt-2 text-[13px] text-mute">
              {DATASETS.find((d) => d.value === dataset)?.hint}
              {!isTrained(model, dataset) && '. Not trained for this model yet'}
            </p>
          </div>

          <fieldset>
            <legend className="text-[13px] font-medium text-ink">Model</legend>
            <div className="mt-2 space-y-1">
              {MODELS.map((m) => {
                const active = model === m.value;
                return (
                  <label
                    key={m.value}
                    className={`flex cursor-pointer gap-3 rounded-xl px-3 py-2.5 transition-colors ${
                      active ? 'bg-wash' : 'hover:bg-wash/60'
                    }`}
                  >
                    <input
                      type="radio"
                      name="model"
                      value={m.value}
                      checked={active}
                      onChange={() => choose(setModel, 'model')(m.value)}
                      className="peer sr-only"
                    />
                    <span
                      aria-hidden="true"
                      className={`mt-[3px] grid h-4 w-4 shrink-0 place-items-center rounded-full border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-ink peer-focus-visible:ring-offset-2 ${
                        active ? 'border-ink' : 'border-rule-strong'
                      }`}
                    >
                      {active && <motion.span layoutId="model-dot" className="h-2 w-2 rounded-full bg-ink" />}
                    </span>
                    <span>
                      <span className="block text-[14px] font-medium text-ink">
                        {m.label}
                        {!isTrained(m.value, dataset) && (
                          <span className="ml-1.5 font-normal text-mute">no checkpoint</span>
                        )}
                      </span>
                      <span className="block text-[12.5px] leading-snug text-graphite">{m.desc}</span>
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        </aside>

        {/* Output */}
        <section aria-label="Prediction" className="min-w-0 space-y-4">
          <AnimatePresence>
            {error && (
              <motion.div
                role="alert"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: 'auto' }}
                exit={{ opacity: 0, height: 0 }}
                className="overflow-hidden"
              >
                <div className="rounded-xl bg-error-bg px-4 py-3 text-[14px] text-error">
                  <div className="font-medium">{error}</div>
                  <div className="mt-1.5 text-[13px] text-[#7b2d22]">
                    From the repository root:{' '}
                    <code className="rounded bg-white/60 px-1.5 py-0.5 font-mono text-[12.5px]">make api</code>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>

          {data?.isMock && (
            <div className="flex gap-3 rounded-xl bg-notice-bg px-4 py-3 text-[14px] text-notice">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <p>
                <span className="font-medium">Demo values, not predictions.</span> No checkpoint was found for this model
                and task, so the numbers and atom scores below are placeholders. Train one with{' '}
                <code className="font-mono text-[12.5px]">python train_all.py</code>.
              </p>
            </div>
          )}

          <div className="overflow-hidden rounded-[20px] border border-rule bg-plate">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-3.5">
              <div className="min-w-0">
                <div className="text-[15px] font-semibold text-ink">
                  {data ? exampleName ?? prettyFormula(data.molFormula) : 'No molecule yet'}
                </div>
                {data && (
                  <div className="truncate font-mono text-[12px] text-mute" title={data.canonicalSmiles}>
                    {data.canonicalSmiles}
                  </div>
                )}
              </div>
              <Segmented
                label="Colour atoms by"
                options={[
                  { value: 'element', label: 'Structure' },
                  { value: 'importance', label: 'Importance' },
                ]}
                value={view}
                onChange={setView}
                size="sm"
              />
            </div>

            <div className={`relative transition-opacity duration-300 ${loading && data ? 'opacity-40' : ''}`}>
              {data ? (
                <Structure
                  graph={data.graph}
                  mode={view}
                  width={720}
                  height={440}
                  maxBond={64}
                  label={`Structure of ${exampleName ?? data.molFormula}, ${data.graph.nodes.length} atoms, coloured by ${view}.`}
                />
              ) : (
                <div className="grid aspect-[720/440] place-items-center px-8 text-center">
                  {loading ? (
                    <span className="inline-flex items-center gap-2 text-[14px] text-graphite">
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" /> Drawing the molecule
                    </span>
                  ) : (
                    <p className="max-w-[36ch] text-[15px] text-graphite">
                      Pick an example on the left, or paste a SMILES string, to draw the molecule here.
                    </p>
                  )}
                </div>
              )}
            </div>

            {data && (
              <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-rule px-5 py-3 text-[12.5px] text-graphite">
                {view === 'element' ? (
                  elements.map((el) => (
                    <span key={el} className="inline-flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full" style={{ background: elementColor(el) }} />
                      {ELEMENT_NAMES[el] ?? el}
                    </span>
                  ))
                ) : (
                  <span className="inline-flex items-center gap-2">
                    Low
                    <span className="flex h-2.5 overflow-hidden rounded-full">
                      {IMPORTANCE_STOPS.map((c) => (
                        <span key={c} className="w-5" style={{ background: c }} />
                      ))}
                    </span>
                    High importance
                    <span className="text-mute">
                      {request?.model === 'proposed'
                        ? '(readout attention per atom, edge gate per bond)'
                        : '(gradient saliency per atom)'}
                    </span>
                  </span>
                )}
                <span className="tabular ml-auto text-mute">
                  {data.graph.nodes.length} atoms, {data.graph.edges.length} bonds, {data.molWeight.toFixed(1)} g/mol
                </span>
              </div>
            )}
          </div>

          {data && request && (
            <div className={`rounded-[20px] border border-rule bg-plate p-5 transition-opacity duration-300 sm:p-6 ${loading ? 'opacity-40' : ''}`}>
              <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[15px] font-semibold text-ink">Prediction</h2>
                <span className="text-[13px] text-mute">
                  {MODELS.find((m) => m.value === request.model)?.label}, trained on{' '}
                  {DATASETS.find((d) => d.value === request.dataset)?.label}
                </span>
              </div>
              <PredictionReadout
                key={`${request.smiles}-${request.model}-${request.dataset}`}
                dataset={request.dataset}
                predictions={data.predictions}
                molWeight={data.molWeight}
              />

              <div className="mt-6 border-t border-rule pt-3">
                <button
                  type="button"
                  aria-expanded={showRaw}
                  onClick={() => setShowRaw((v) => !v)}
                  className="inline-flex items-center gap-1.5 rounded-md py-1 text-[13px] text-graphite transition-colors hover:text-ink"
                >
                  <motion.span animate={{ rotate: showRaw ? 180 : 0 }} transition={{ duration: 0.2 }} className="inline-flex">
                    <ChevronDown className="h-4 w-4" aria-hidden="true" />
                  </motion.span>
                  API response
                </button>
                <AnimatePresence initial={false}>
                  {showRaw && (
                    <motion.div
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      exit={{ height: 0, opacity: 0 }}
                      transition={{ duration: 0.25, ease: [0.25, 1, 0.5, 1] }}
                      className="overflow-hidden"
                    >
                      <pre className="mt-3 max-h-72 overflow-auto rounded-xl bg-paper p-4 font-mono text-[12px] leading-relaxed text-ink">
                        {JSON.stringify(
                          { ...data, graph: `${data.graph.nodes.length} nodes, ${data.graph.edges.length} edges` },
                          null,
                          2,
                        )}
                      </pre>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
          )}
        </section>
      </div>
    </main>
  );
};
