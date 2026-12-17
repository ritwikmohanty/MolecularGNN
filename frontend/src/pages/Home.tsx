import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { MessagePassing } from '../components/MessagePassing';
import { ResultsFigure } from '../components/ResultsFigure';
import { IS_LOCAL_API } from '../api/client';
import { EXAMPLES } from '../data/examples';
import { ROWS, descriptorGain, generatedDate } from '../lib/results';

const STEPS = [
  {
    title: 'Parse',
    body: 'RDKit reads the SMILES string into atoms and bonds. Each atom becomes a 73-dimensional feature vector, each bond a 10-dimensional one. Hydrogens stay implicit, as a count on their atom.',
  },
  {
    title: 'Pass messages',
    body: 'Three layers. Every atom updates from its bonded neighbours, and the bond vector is part of each message, so a double bond and a single bond between the same atoms say different things.',
  },
  {
    title: 'Pool',
    body: 'The readout joins a plain mean over all atoms with an attention-weighted sum. One functional group can dominate without the molecule losing its bulk character.',
  },
  {
    title: 'Predict',
    body: 'A small head maps the 256-dimensional molecule vector to each task. The attention weights come back with the prediction as a score for every atom.',
  },
];

const PICKS = ['Caffeine', 'Aspirin', 'Dopamine', 'Penicillin G'];

export const Home: React.FC = () => {
  const navigate = useNavigate();
  const [smiles, setSmiles] = useState('');
  const runs = ROWS.reduce((sum, r) => sum + Object.values(r.cells).reduce((s, c) => s + c.n, 0), 0);
  const gain = descriptorGain();

  const go = (s: string) => navigate(`/playground?smiles=${encodeURIComponent(s)}`);

  return (
    <main>
      {/* Hero */}
      <section className="mx-auto grid max-w-[1200px] items-center gap-12 px-5 pb-20 pt-12 sm:px-8 md:pt-20 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] lg:gap-16">
        <div>
          <h1 className="max-w-[13ch] text-[2.75rem] font-medium leading-[1.03] tracking-[-0.035em] text-ink [font-stretch:92%] sm:text-[3.5rem] xl:text-display">
            Molecular properties, read from the graph.
          </h1>
          <p className="mt-6 max-w-[52ch] text-[17px] leading-relaxed text-graphite">
            Atoms are nodes and bonds are edges. This project trains four graph neural networks to predict solubility,
            toxicity and blood-brain barrier permeability from that graph, benchmarks them in seeded, logged runs, and
            shows which atoms each prediction leaned on.
          </p>

          <form
            className="mt-9 max-w-[480px]"
            onSubmit={(e) => {
              e.preventDefault();
              if (smiles.trim()) go(smiles.trim());
            }}
          >
            <label htmlFor="hero-smiles" className="text-[14px] font-medium text-ink">
              Try a molecule
            </label>
            <div className="mt-2 flex rounded-xl border border-rule-strong bg-plate p-1 transition-shadow focus-within:border-ink focus-within:shadow-[0_0_0_3px_rgba(27,29,32,0.08)]">
              <input
                id="hero-smiles"
                value={smiles}
                onChange={(e) => setSmiles(e.target.value)}
                placeholder="Paste a SMILES string, e.g. CCO"
                spellCheck={false}
                autoComplete="off"
                className="min-w-0 flex-1 bg-transparent px-3 font-mono text-[14px] text-ink placeholder:font-sans placeholder:text-mute focus:outline-none"
              />
              <button
                type="submit"
                className="shrink-0 rounded-[9px] bg-ink px-4 py-2 text-[14px] font-medium text-paper transition-colors hover:bg-[#33363b]"
              >
                Predict
              </button>
            </div>
            <p className="mt-3 text-[14px] leading-relaxed text-graphite">
              or open{' '}
              {PICKS.map((name, i) => {
                const ex = EXAMPLES.find((e) => e.name === name);
                if (!ex) return null;
                return (
                  <React.Fragment key={name}>
                    <button type="button" onClick={() => go(ex.smiles)} className="link-quiet text-ink">
                      {name}
                    </button>
                    {i < PICKS.length - 2 ? ', ' : i === PICKS.length - 2 ? ' or ' : ''}
                  </React.Fragment>
                );
              })}
            </p>
          </form>
        </div>

        <MessagePassing />
      </section>

      {/* Pipeline */}
      <section className="border-t border-rule bg-plate/60">
        <div className="mx-auto max-w-[1200px] px-5 py-20 sm:px-8">
          <h2 className="max-w-[24ch] text-[1.875rem] font-medium leading-tight tracking-[-0.025em] text-ink sm:text-[2.25rem]">
            From a line of text to a prediction, in four steps.
          </h2>
          <ol className="mt-12 grid gap-x-8 gap-y-10 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((s, i) => (
              <li key={s.title} className="border-t border-ink pt-4">
                <div className="flex items-baseline gap-3">
                  <span className="tabular text-[13px] text-mute">{i + 1}</span>
                  <h3 className="text-[17px] font-semibold text-ink">{s.title}</h3>
                </div>
                <p className="mt-3 text-[15px] leading-relaxed text-graphite">{s.body}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Results */}
      <section className="border-t border-rule">
        <div className="mx-auto max-w-[1200px] px-5 py-20 sm:px-8">
          <div className="grid gap-10 lg:grid-cols-[minmax(0,4fr)_minmax(0,7fr)] lg:gap-16">
            <div>
              <h2 className="max-w-[16ch] text-[1.875rem] font-medium leading-tight tracking-[-0.025em] text-ink sm:text-[2.25rem]">
                The proposed model wins nowhere.
              </h2>
              <div className="mt-6 space-y-4 text-[16px] leading-relaxed text-graphite">
                <p>
                  Four architectures share one feature set, one scaffold split and one untuned configuration, so the
                  differences come from architecture alone. GAT leads ESOL and Tox21. GCN leads BBBP. The edge-aware model
                  is competitive and never best.
                </p>
                {gain && (
                  <p>
                    The larger effect is not architectural. Ten cheap RDKit descriptors cut ESOL error by{' '}
                    <span className="tabular text-ink">
                      {gain.min.toFixed(2)} to {gain.max.toFixed(2)}
                    </span>{' '}
                    for every model, several times the gap between any two architectures.
                  </p>
                )}
              </div>
              <p className="mt-8 text-[13px] text-mute">
                {runs} logged runs, aggregated {generatedDate()}.
              </p>
              <Link
                to="/method#results"
                className="mt-6 inline-flex rounded-full border border-rule-strong px-4 py-2 text-[14px] font-medium text-ink transition-colors hover:border-ink"
              >
                Read the method and full table
              </Link>
            </div>
            <ResultsFigure />
          </div>
        </div>
      </section>

      {/* Explainability caveat + playground */}
      <section className="border-t border-rule bg-ink text-paper">
        <div className="mx-auto grid max-w-[1200px] gap-10 px-5 py-20 sm:px-8 md:grid-cols-2 md:gap-16">
          <div>
            <h2 className="max-w-[20ch] text-[1.875rem] font-medium leading-tight tracking-[-0.025em] sm:text-[2.25rem]">
              See where the model put its attention.
            </h2>
            <p className="mt-5 max-w-[48ch] text-[16px] leading-relaxed text-[#b9bcc1]">
              The playground colours each atom by the readout's attention weight and each bond by the third layer's
              edge gate. Treat it as a sanity check rather than proof: attention shows where the network put mass, not
              what caused the prediction.
            </p>
          </div>
          <div className="flex flex-col justify-end gap-3 md:items-end">
            <Link
              to="/playground"
              className="inline-flex rounded-full bg-paper px-5 py-2.5 text-[15px] font-medium text-ink transition-colors hover:bg-white"
            >
              Open the playground
            </Link>
            {IS_LOCAL_API && (
              <span className="text-[13px] text-[#8f939a]">Needs the API running locally on port 8000.</span>
            )}
          </div>
        </div>
      </section>
    </main>
  );
};
