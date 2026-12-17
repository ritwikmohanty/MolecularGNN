import React, { useEffect, useMemo, useRef, useState } from 'react';
import { AnimatePresence, motion, useInView, useReducedMotion } from 'framer-motion';
import { RotateCcw } from 'lucide-react';
import { Structure } from './Structure';
import { CAFFEINE } from '../data/caffeine';
import { hopDistances } from '../lib/chem';

const LAYERS = [0, 1, 2, 3] as const;
// Imidazole N on the five-membered ring: three hops reach most, not all, of caffeine.
const DEFAULT_FOCUS = 8;
const STEP_MS = 1500;

const CAPTIONS = [
  'Before any layer runs, the selected atom knows only its own 73 features.',
  'One layer in, it has received a message from each directly bonded neighbour.',
  'Two layers: messages have relayed in from atoms two bonds away.',
  'Three layers, the depth this model uses. Whatever lies beyond is invisible to this atom.',
];

/**
 * Hero figure. One atom's receptive field grows as message-passing layers run.
 * Plays once when it scrolls into view; after that the reader drives it.
 */
export const MessagePassing: React.FC = () => {
  const reduce = useReducedMotion();
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, amount: 0.4 });
  const [focus, setFocus] = useState(DEFAULT_FOCUS);
  const [layer, setLayer] = useState(reduce ? 3 : 0);
  const [playing, setPlaying] = useState(false);

  const distances = useMemo(() => hopDistances(CAFFEINE, focus), [focus]);
  const reached = [...distances.values()].filter((d) => d <= layer).length;

  // Autoplay 0 -> 3 once, the first time the figure is seen; afterwards only on Replay.
  const [autoplayed, setAutoplayed] = useState(false);
  const running = !reduce && layer < 3 && (playing || (inView && !autoplayed));

  useEffect(() => {
    if (!running) return;
    const t = setTimeout(() => {
      // Hand the run over from the in-view trigger to `playing` so it continues to layer 3.
      setAutoplayed(true);
      setPlaying(true);
      setLayer((l) => Math.min(3, l + 1));
    }, layer === 0 ? 700 : STEP_MS);
    return () => clearTimeout(t);
  }, [running, layer]);

  const replay = () => {
    setAutoplayed(true);
    setPlaying(!reduce);
    setLayer(reduce ? 3 : 0);
  };

  const selectAtom = (id: number) => {
    setFocus(id);
    replay();
  };

  return (
    <figure ref={ref} className="relative overflow-hidden rounded-[20px] border border-rule bg-plate">
      <div className="flex items-baseline justify-between gap-4 px-5 pt-4 sm:px-6 sm:pt-5">
        <div className="min-w-0">
          <div className="text-[15px] font-semibold text-ink">Caffeine</div>
          <div className="truncate font-mono text-[12px] text-mute">Cn1cnc2c1c(=O)n(C)c(=O)n2C</div>
        </div>
        <div className="tabular shrink-0 text-[13px] text-graphite" aria-live="polite">
          {reached} of {CAFFEINE.nodes.length} atoms in view
        </div>
      </div>

      <Structure
        graph={CAFFEINE}
        mode="field"
        distances={distances}
        layer={layer}
        focus={focus}
        onAtomSelect={selectAtom}
        width={560}
        height={340}
        maxBond={76}
        label={`Caffeine molecular graph. After ${layer} message-passing layers, ${reached} of ${CAFFEINE.nodes.length} atoms are within the selected atom's receptive field.`}
      />

      <figcaption className="border-t border-rule px-5 py-4 sm:px-6">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
          <div role="group" aria-label="Message-passing layer" className="flex items-center gap-1">
            <span className="mr-2 text-[13px] text-graphite">Layer</span>
            {LAYERS.map((l) => (
              <button
                key={l}
                type="button"
                aria-pressed={layer === l}
                onClick={() => {
                  setPlaying(false);
                  setAutoplayed(true);
                  setLayer(l);
                }}
                className={`tabular relative h-8 w-8 rounded-full text-[13px] font-medium transition-colors ${
                  layer === l ? 'text-paper' : l < layer ? 'text-ink hover:bg-wash' : 'text-mute hover:bg-wash hover:text-ink'
                }`}
              >
                {layer === l && (
                  <motion.span
                    layoutId="layer-dot"
                    className="absolute inset-0 rounded-full bg-ink"
                    transition={{ type: 'spring', stiffness: 500, damping: 38 }}
                  />
                )}
                <span className="relative">{l}</span>
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={replay}
            className="ml-auto inline-flex items-center gap-1.5 rounded-full px-2.5 py-1.5 text-[13px] text-graphite transition-colors hover:bg-wash hover:text-ink"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Replay
          </button>
        </div>
        <div className="relative mt-3 min-h-[44px] text-[14px] leading-relaxed text-graphite">
          <AnimatePresence mode="wait" initial={false}>
            <motion.p
              key={layer}
              initial={{ opacity: 0, y: reduce ? 0 : 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: reduce ? 0 : -4 }}
              transition={{ duration: 0.2 }}
            >
              {CAPTIONS[layer]}
            </motion.p>
          </AnimatePresence>
        </div>
        <p className="mt-1 text-[12.5px] text-mute">Select any atom to watch the field grow from there.</p>
      </figcaption>
    </figure>
  );
};
