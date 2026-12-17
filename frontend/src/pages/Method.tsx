import React, { useEffect, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { ResultsFigure } from '../components/ResultsFigure';
import { REPO_URL } from '../components/Shell';
import { DATASETS, ROWS, formatCell, generatedDate, leads, BASE_ROWS } from '../lib/results';

const SECTIONS = [
  { id: 'overview', title: 'Overview' },
  { id: 'graph', title: 'From SMILES to a graph' },
  { id: 'model', title: 'The model' },
  { id: 'results', title: 'Results' },
  { id: 'protocol', title: 'Experimental protocol' },
  { id: 'masking', title: 'Sparse multi-task labels' },
  { id: 'explainability', title: 'Explainability' },
  { id: 'limitations', title: 'Limitations' },
  { id: 'references', title: 'References' },
];

const ATOM_FEATURES: [string, string, number][] = [
  ['Atomic symbol', 'one-hot, 43 elements + other', 44],
  ['Degree, 0 to 10', 'one-hot + other', 12],
  ['Formal charge', 'scalar', 1],
  ['Hydrogen count, 0 to 4', 'one-hot + other', 6],
  ['In ring', 'binary', 1],
  ['Is aromatic', 'binary', 1],
  ['Hybridisation, SP to SP3D2', 'one-hot', 5],
  ['Chirality', 'one-hot', 3],
];

const BOND_FEATURES: [string, string, number][] = [
  ['Bond type', 'one-hot: single, double, triple, aromatic', 4],
  ['Is conjugated', 'binary', 1],
  ['Is in ring', 'binary', 1],
  ['Stereo', 'one-hot: none, any, Z, E', 4],
];

const ARCH = [
  { name: 'Input', detail: 'SMILES string, canonicalised by RDKit', dims: 'text' },
  { name: 'Graph', detail: 'Atoms and bonds, both edge directions stored', dims: 'N × 73, E × 10' },
  { name: 'Edge-conditioned conv 1', detail: 'msg = MLP([xᵢ ‖ xⱼ ‖ eᵢⱼ]), residual + LayerNorm', dims: 'N × 128' },
  { name: 'Edge-conditioned conv 2', detail: 'Bond features re-enter at every hop', dims: 'N × 128' },
  { name: 'Gated conv 3', detail: 'αᵢⱼ = σ(Linear([xᵢ ‖ eᵢⱼ])) scales each message', dims: 'N × 128' },
  { name: 'Readout', detail: 'Mean pool ‖ attention pool, weights sum to 1 per molecule', dims: '256' },
  { name: 'Head', detail: 'MLP to one output per task', dims: 'tasks' },
];

const BASELINES = [
  ['GCN', 'Kipf & Welling', 'ignored', 'mean', '~0.05 M'],
  ['GAT', 'Veličković et al.', 'ignored', 'mean', '~0.05 M'],
  ['MPNN', 'Gilmer et al., NNConv', 'edge network to weight matrix', 'mean', '~1.44 M'],
  ['EdgeAware (ours)', 'this project', 'concatenated into each message', 'mean + attention', '~0.25 M'],
];

const PROTOCOL = [
  ['Split', 'Bemis-Murcko scaffold split via DeepChem, so the test set holds chemical cores unseen in training.'],
  ['Seeding', 'One call seeds Python, NumPy, PyTorch and a seeded DataLoader generator before any weight exists.'],
  ['Masking', 'Loss and metrics run over measured labels only.'],
  ['Model selection', 'The best validation epoch is restored before the test split is touched, so the reported metric belongs to the checkpoint on disk.'],
  ['Units', 'Regression targets are z-scored for training and inverted afterwards, so RMSE is in log mol/L. The API applies the same inverse.'],
  ['Logging', 'Each run writes its config, git commit, per-epoch curve, per-task AUCs and test metric to one JSON file.'],
  ['Aggregation', 'aggregate_results.py reduces those logs to mean ± std, flags single-seed cells and regenerates every table, including this page’s.'],
];

const REFERENCES = [
  { who: 'Kipf & Welling, 2017', title: 'Semi-Supervised Classification with Graph Convolutional Networks', venue: 'ICLR', url: 'https://arxiv.org/abs/1609.02907', note: 'The GCN baseline.' },
  { who: 'Veličković et al., 2018', title: 'Graph Attention Networks', venue: 'ICLR', url: 'https://arxiv.org/abs/1710.10903', note: 'The GAT baseline.' },
  { who: 'Gilmer et al., 2017', title: 'Neural Message Passing for Quantum Chemistry', venue: 'ICML', url: 'https://arxiv.org/abs/1704.01212', note: 'The MPNN baseline.' },
  { who: 'Xiong et al., 2020', title: 'Pushing the Boundaries of Molecular Representation for Drug Discovery with the Graph Attention Mechanism', venue: 'J. Med. Chem.', url: 'https://pubs.acs.org/doi/10.1021/acs.jmedchem.9b00959', note: 'AttentiveFP, which inspired the attention readout.' },
  { who: 'Wu et al., 2018', title: 'MoleculeNet: A Benchmark for Molecular Machine Learning', venue: 'Chem. Sci.', url: 'https://arxiv.org/abs/1703.00564', note: 'Datasets and scaffold splitting.' },
  { who: 'Ying et al., 2019', title: 'GNNExplainer: Generating Explanations for Graph Neural Networks', venue: 'NeurIPS', url: 'https://arxiv.org/abs/1903.03894', note: 'The optional explainer path.' },
];

const H2: React.FC<{ id: string; children: React.ReactNode }> = ({ id, children }) => (
  <h2 id={id} className="scroll-mt-24 text-[1.75rem] font-medium leading-tight tracking-[-0.025em] text-ink sm:text-[2rem]">
    {children}
  </h2>
);

const Code: React.FC<{ children: string }> = ({ children }) => (
  <pre className="my-6 overflow-x-auto rounded-xl border border-rule bg-plate px-5 py-4 font-mono text-[13px] leading-relaxed text-ink">
    {children}
  </pre>
);

const Table: React.FC<{ head: string[]; rows: React.ReactNode[][]; align?: ('left' | 'right')[]; caption?: string }> = ({
  head,
  rows,
  align = [],
  caption,
}) => (
  <div className="my-6 overflow-x-auto rounded-xl border border-rule bg-plate">
    <table className="w-full min-w-[520px] text-left text-[14px]">
      {caption && <caption className="sr-only">{caption}</caption>}
      <thead>
        <tr className="border-b border-rule text-[13px] text-graphite">
          {head.map((h, i) => (
            <th key={h} scope="col" className={`px-4 py-3 font-medium ${align[i] === 'right' ? 'text-right' : ''}`}>
              {h}
            </th>
          ))}
        </tr>
      </thead>
      <tbody className="divide-y divide-rule">
        {rows.map((r, i) => (
          <tr key={i}>
            {r.map((c, j) => (
              <td key={j} className={`px-4 py-2.5 text-graphite ${align[j] === 'right' ? 'tabular text-right' : ''} ${j === 0 ? 'text-ink' : ''}`}>
                {c}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

function useActiveSection(ids: string[]) {
  const [active, setActive] = useState(ids[0]);
  useEffect(() => {
    const io = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible[0]) setActive(visible[0].target.id);
      },
      { rootMargin: '-80px 0px -65% 0px' },
    );
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) io.observe(el);
    });
    return () => io.disconnect();
  }, [ids]);
  return active;
}

export const Method: React.FC = () => {
  const active = useActiveSection(SECTIONS.map((s) => s.id));
  const sum = (rows: [string, string, number][]) => rows.reduce((s, r) => s + r[2], 0);

  return (
    <main className="mx-auto w-full max-w-[1200px] px-5 pb-24 pt-10 sm:px-8">
      <div className="grid gap-12 xl:grid-cols-[200px_minmax(0,1fr)]">
        <nav aria-label="On this page" className="hidden xl:block">
          <ul className="sticky top-24 space-y-0.5 border-l border-rule text-[13.5px]">
            {SECTIONS.map((s) => (
              <li key={s.id}>
                <a
                  href={`#${s.id}`}
                  aria-current={active === s.id ? 'location' : undefined}
                  className={`-ml-px block border-l py-1.5 pl-4 transition-colors ${
                    active === s.id ? 'border-ink font-medium text-ink' : 'border-transparent text-graphite hover:text-ink'
                  }`}
                >
                  {s.title}
                </a>
              </li>
            ))}
          </ul>
        </nav>

        <article className="min-w-0 max-w-[760px]">
          <header id="overview" className="scroll-mt-24">
            <h1 className="text-[2.25rem] font-medium leading-[1.08] tracking-[-0.03em] text-ink sm:text-[3rem]">
              Method and results
            </h1>
            <div className="prose-lab mt-6">
              <p>
                MolecularGNN treats a molecule as what it is: a graph. It implements an edge-conditioned,
                attention-pooled network alongside GCN, GAT and MPNN baselines, and evaluates all four on MoleculeNet
                benchmarks under a scaffold split with three seeds per cell.
              </p>
              <p>
                The comparison is built to be fair rather than flattering. Every model shares one featurisation, one split
                and one untuned configuration, and every number on this page is generated from logged runs. The result
                is a clear negative: the proposed model is competitive and never best.
              </p>
            </div>
          </header>

          <section className="mt-20">
            <H2 id="graph">From SMILES to a graph</H2>
            <div className="prose-lab mt-5">
              <p>
                RDKit parses a SMILES string such as <code>Cn1cnc2c1c(=O)n(C)c(=O)n2C</code> into atoms and bonds. A Morgan
                fingerprint would hash substructures into a fixed bit vector, which is fast but lossy and frozen before the
                model sees it. A graph keeps the topology and lets the network learn which substructures matter. The cost
                is that it has to learn chemistry a fingerprint encodes by construction, which is why comparing against
                simple baselines matters.
              </p>
            </div>
            <Table
              caption="Atom features"
              head={['Atom feature', 'Encoding', 'Dims']}
              align={['left', 'left', 'right']}
              rows={[...ATOM_FEATURES.map((r) => [r[0], r[1], r[2]]), [<strong key="t">Total</strong>, '', <strong key="s">{sum(ATOM_FEATURES)}</strong>]]}
            />
            <Table
              caption="Bond features"
              head={['Bond feature', 'Encoding', 'Dims']}
              align={['left', 'left', 'right']}
              rows={[...BOND_FEATURES.map((r) => [r[0], r[1], r[2]]), [<strong key="t">Total</strong>, '', <strong key="s">{sum(BOND_FEATURES)}</strong>]]}
            />
            <div className="prose-lab">
              <p>
                <strong>Edges are stored in both directions,</strong> interleaved: bond <em>k</em> becomes edges 2k and
                2k+1. Anything that maps directed edges back to bonds has to pair them that way. <strong>Hydrogens stay
                implicit,</strong> counted on their atom rather than added as nodes, which roughly halves graph size at no
                measured cost.
              </p>
            </div>
          </section>

          <section className="mt-20">
            <H2 id="model">The model</H2>
            <div className="prose-lab mt-5">
              <p>
                EdgeAwareAttentiveGNN changes two things in a standard message-passing network. Both concern information
                that ordinary graph convolutions discard.
              </p>
            </div>

            <ol className="my-8 rounded-xl border border-rule bg-plate px-5 py-5">
              {ARCH.map((a, i) => (
                <li key={a.name} className="relative flex gap-4 pb-5 last:pb-0">
                  {i < ARCH.length - 1 && <span className="absolute left-[5px] top-4 h-full w-px bg-rule-strong" aria-hidden="true" />}
                  <span className="relative mt-1.5 h-[11px] w-[11px] shrink-0 rounded-full border-2 border-ink bg-plate" aria-hidden="true" />
                  <div className="flex min-w-0 flex-1 flex-wrap items-baseline justify-between gap-x-4">
                    <div className="min-w-0">
                      <div className="text-[15px] font-medium text-ink">{a.name}</div>
                      <div className="text-[13.5px] text-graphite">{a.detail}</div>
                    </div>
                    <div className="tabular shrink-0 font-mono text-[12.5px] text-mute">{a.dims}</div>
                  </div>
                </li>
              ))}
            </ol>

            <h3 className="mt-10 text-[18px] font-semibold text-ink">Bond features condition every message</h3>
            <div className="prose-lab mt-3">
              <p>
                A plain GCN aggregates neighbours by node features alone, so a single and a double bond between the same
                two atoms produce the same message. Here the bond vector is part of the message itself, and it re-enters
                at every hop rather than being folded in once.
              </p>
            </div>
            <Code>{`msg(i,j) = MLP([ x_i ‖ x_j ‖ e_ij ])
x_i      ← LayerNorm( x_i + Linear( Σ_j msg(i,j) ) )

# layer 3 adds a gate that can down-weight uninformative bonds
α_ij = sigmoid( Linear([ x_i ‖ e_ij ]) )
x_i  ← LayerNorm( x_i + Linear( Σ_j α_ij · msg(i,j) ) )`}</Code>

            <h3 className="mt-10 text-[18px] font-semibold text-ink">The readout keeps two views</h3>
            <div className="prose-lab mt-3">
              <p>
                Mean pooling treats every atom alike, which is wrong for properties driven by one functional group. Pure
                attention pooling fails the other way and can collapse onto two atoms. The readout concatenates both, and
                normalises attention within each molecule so a 40-atom and a 6-atom molecule both get weights summing to
                one.
              </p>
            </div>
            <Code>{`mean_pool = (1/N) Σ x_i                  → [B, 128]
a_i       = σ(w·x_i) / Σ_j σ(w·x_j)
att_pool  = Σ a_i · x_i                  → [B, 128]
graph     = concat(mean_pool, att_pool)  → [B, 256]`}</Code>

            <h3 className="mt-10 text-[18px] font-semibold text-ink">Baselines</h3>
            <Table
              caption="Baseline architectures"
              head={['Model', 'Source', 'Bond features', 'Readout', 'Params']}
              align={['left', 'left', 'left', 'left', 'right']}
              rows={BASELINES}
            />
          </section>

          <section className="mt-20">
            <H2 id="results">Results</H2>
            <div className="prose-lab mt-5">
              <p>
                Scaffold split, three seeds per cell, mean ± sample standard deviation on the test set. Bold marks the
                column leader among graph-only models; where spreads overlap, the gap is not meaningful.
              </p>
            </div>
            <div className="my-6 overflow-x-auto rounded-xl border border-rule bg-plate">
              <table className="w-full min-w-[620px] text-left text-[14px]">
                <caption className="sr-only">Test-set results per model and dataset</caption>
                <thead>
                  <tr className="border-b border-rule text-[13px] text-graphite">
                    <th scope="col" className="px-4 py-3 font-medium">Model</th>
                    {DATASETS.map((d) => (
                      <th key={d.key} scope="col" className="px-4 py-3 text-right font-medium">
                        {d.label} {d.metric.includes('RMSE') ? 'RMSE' : 'AUC'} {d.better === 'lower' ? '↓' : '↑'}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule">
                  {ROWS.map((r) => (
                    <tr key={r.model} className={r.model.endsWith('-desc') ? 'bg-paper/50' : ''}>
                      <th scope="row" className={`px-4 py-2.5 font-normal ${r.isOurs ? 'font-medium text-ink' : 'text-ink'}`}>
                        {r.label}
                      </th>
                      {DATASETS.map((d) => {
                        const cell = r.cells[d.key];
                        const lead = leads(cell, d.key, BASE_ROWS) && !r.model.endsWith('-desc');
                        return (
                          <td key={d.key} className={`tabular whitespace-nowrap px-4 py-2.5 text-right ${lead ? 'font-semibold text-ink' : cell ? 'text-graphite' : 'text-mute'}`}>
                            {formatCell(cell)}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[13px] text-mute">
              Generated by <span className="font-mono">aggregate_results.py</span> from{' '}
              <span className="font-mono">backend/experiments/runs/</span> on {generatedDate()}.
            </p>

            <div className="my-10 rounded-[20px] border border-rule bg-plate p-5 sm:p-6">
              <ResultsFigure />
            </div>

            <div className="prose-lab">
              <p>
                <strong>No architecture wins everywhere, and the proposed model wins nowhere.</strong> GAT takes ESOL and
                Tox21; GCN takes BBBP. The ranking flips hard enough that GAT is best on two datasets and last on the
                third. On BBBP the two attention models sit roughly 0.05 AUC below GCN and MPNN, several times the seed
                spread.
              </p>
              <p>
                <strong>The descriptor rows are the most useful thing in the table.</strong> Ten cheap RDKit descriptors
                (logP, TPSA, molecular weight, H-bond donors and acceptors, rotatable bonds, ring counts, FractionCSP3,
                heavy atoms) cost 640 to 1,280 parameters and cut ESOL RMSE by 0.26 to 0.34 for every model. For
                solubility, the input representation matters far more than the message-passing scheme: logP is an
                additive atom-contribution model, and asking three layers to rediscover it from one-hot atom types is work
                the network does not need to do.
              </p>
              <p>
                It is also a warning about ablations. Against its own graph-only row, the proposed model improves by 0.26,
                which sounds like a result until the baselines get the same features and improve more. An ablation that
                changes only one model is not evidence that the model is better.
              </p>
              <p>
                Validation and test can disagree sharply under a scaffold split: on BBBP, validation ROC-AUC often sits
                near 0.95 while test is near 0.70. That is why checkpoints are chosen on validation and every number
                reported is test.
              </p>
            </div>
          </section>

          <section className="mt-20">
            <H2 id="protocol">Experimental protocol</H2>
            <dl className="mt-6 divide-y divide-rule rounded-xl border border-rule bg-plate">
              {PROTOCOL.map(([k, v]) => (
                <div key={k} className="grid gap-1 px-5 py-3.5 sm:grid-cols-[150px_1fr] sm:gap-6">
                  <dt className="text-[14px] font-medium text-ink">{k}</dt>
                  <dd className="text-[14.5px] leading-relaxed text-graphite">{v}</dd>
                </div>
              ))}
            </dl>
            <Code>{`make data          # cache datasets, print label coverage
make train-esol    # 4 models × 3 seeds on one dataset
make report        # regenerate RESULTS.md, the README table and every figure`}</Code>
          </section>

          <section className="mt-20">
            <H2 id="masking">Sparse multi-task labels</H2>
            <div className="prose-lab mt-5">
              <p>
                Tox21 asks twelve yes-or-no questions about each molecule, but most molecules were never run through most
                assays. DeepChem encodes an unmeasured result as <code>y = 0</code> with weight <code>w = 0</code>, which
                looks exactly like a true negative if the weights are ignored.
              </p>
              <p>
                On the Tox21 scaffold split, <strong>15.4% of training and 23.9% of test label slots carry no
                measurement.</strong> Treating them as negatives would teach the model that untested compounds are safe,
                then reward it for saying so. The weight tensor travels with each graph and gates both loss and metrics:
              </p>
            </div>
            <Code>{`mask = w > 0
loss = criterion(out[mask], y[mask])   # None when a batch has no labels at all`}</Code>
            <div className="prose-lab">
              <p>
                A batch with nothing measured is skipped rather than back-propagated, since the mean of an empty tensor is
                NaN. AUC is computed per task over measured labels, and a task left with one class after masking is
                skipped rather than scored as 0.5.
              </p>
            </div>
          </section>

          <section className="mt-20">
            <H2 id="explainability">Explainability</H2>
            <div className="prose-lab mt-5">
              <p>
                Every prediction returns two importance signals. <strong>Per atom:</strong> the readout's attention weight,
                already computed in the forward pass. <strong>Per bond:</strong> layer three's edge gate, recomputed on the
                inputs that layer saw and averaged over the bond's two directions. Baselines have no gate, so they fall
                back to gradient saliency for atoms.
              </p>
              <p>
                These are attention weights, not causal attributions. They show where the network put mass, which is useful
                for sanity checks and not the same as showing a substructure caused the prediction.
              </p>
            </div>
          </section>

          <section className="mt-20">
            <H2 id="limitations">Limitations</H2>
            <ul className="prose-lab mt-5 list-disc space-y-3 pl-5 marker:text-rule-strong">
              <li>
                <strong>Seeds vary initialisation, not the split.</strong> The scaffold splitter is deterministic, so the
                reported spread covers weights and batch order only. Variance across different splits would likely be
                wider.
              </li>
              <li>
                <strong>No hyperparameter tuning.</strong> One shared configuration makes the comparison fair and leaves
                every model short of its best.
              </li>
              <li>
                <strong>No class-imbalance handling.</strong> HIV and several Tox21 assays are heavily skewed and the loss
                uses no positive weighting. PR-AUC would be the more informative metric there.
              </li>
              <li>
                <strong>Bond-less molecules are dropped,</strong> since message passing over an empty edge set does nothing.
                This affects a handful of single-atom entries.
              </li>
              <li>
                <strong>Not comparable to published numbers.</strong> The scaffold split is harder than the random splits
                behind most MoleculeNet figures. The table supports comparison within this repository, nothing wider.
              </li>
            </ul>
          </section>

          <section className="mt-20">
            <H2 id="references">References</H2>
            <ol className="mt-6 space-y-5">
              {REFERENCES.map((r, i) => (
                <li key={r.url} className="grid grid-cols-[24px_1fr] gap-3">
                  <span className="tabular pt-0.5 text-[14px] text-mute">{i + 1}</span>
                  <div>
                    <a
                      href={r.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="group inline text-[15.5px] font-medium leading-snug text-ink"
                    >
                      <span className="link-quiet">{r.title}</span>
                      <ArrowUpRight className="ml-1 inline h-3.5 w-3.5 text-mute transition-colors group-hover:text-ink" aria-hidden="true" />
                    </a>
                    <div className="mt-0.5 text-[14px] text-graphite">
                      {r.who}, <em>{r.venue}</em>. {r.note}
                    </div>
                  </div>
                </li>
              ))}
            </ol>
            <p className="mt-12 text-[14px] text-graphite">
              Per-seed values and the git commit behind every run are in{' '}
              <a className="link-quiet text-ink" href={`${REPO_URL}/blob/main/backend/experiments/RESULTS.md`} target="_blank" rel="noopener noreferrer">
                RESULTS.md
              </a>
              .
            </p>
          </section>
        </article>
      </div>
    </main>
  );
};
