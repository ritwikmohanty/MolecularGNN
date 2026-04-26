import React, { useState, useEffect, useRef } from 'react';
import { Search, X, Shuffle, CheckCircle, XCircle, Loader2 } from 'lucide-react';
import { validateSmiles } from '../api/client';
import type { ValidationResponse } from '../types/molecule';

interface Props {
  value: string;
  onChange: (v: string) => void;
  onSubmit: (canonicalSmiles: string) => void;
  onRandomize: () => void;
  loading?: boolean;
}

export const MoleculeInput: React.FC<Props> = ({ value, onChange, onSubmit, onRandomize, loading }) => {
  const [validation, setValidation] = useState<ValidationResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (!value.trim()) {
      setValidation(null);
      return;
    }
    if (debounceRef.current) clearTimeout(debounceRef.current);
    setValidating(true);
    debounceRef.current = setTimeout(async () => {
      try {
        const result = await validateSmiles(value.trim());
        setValidation(result);
      } catch {
        setValidation({ valid: false, error: 'Backend not reachable — start the API server.' });
      } finally {
        setValidating(false);
      }
    }, 500);
  }, [value]);

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (validation?.valid) {
      onSubmit(validation.canonicalSmiles ?? value.trim());
    }
  };

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter') handleSubmit();
  };

  const isValid = validation?.valid === true;
  const isInvalid = !validating && value.trim() && validation !== null && !validation.valid;

  return (
    <div className="space-y-3">
      <label className="block text-xs font-semibold text-slate-400 uppercase tracking-widest">
        SMILES Input
      </label>

      <form onSubmit={handleSubmit} className="relative">
        <input
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={handleKey}
          placeholder="e.g. CCO (ethanol) or Cn1cnc2c1c(=O)n(C)c(=O)n2C (caffeine)"
          className="w-full bg-slate-900 border border-slate-700 rounded-xl px-4 py-3 pr-16 font-mono text-sm text-slate-100 placeholder-slate-600 focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition"
          spellCheck={false}
          autoComplete="off"
        />
        <div className="absolute right-3 top-1/2 -translate-y-1/2 flex items-center gap-1.5">
          {validating && <Loader2 className="w-4 h-4 text-slate-400 animate-spin" />}
          {!validating && isValid && <CheckCircle className="w-4 h-4 text-emerald-400" />}
          {!validating && isInvalid && <XCircle className="w-4 h-4 text-red-400" />}
          {value && (
            <button type="button" onClick={() => { onChange(''); setValidation(null); }}
              className="text-slate-500 hover:text-slate-300 transition p-0.5">
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </form>

      {isValid && validation && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs bg-slate-900/60 rounded-lg px-3 py-2">
          <span className="font-mono text-emerald-400 font-medium">{validation.molFormula}</span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-400">{validation.molWeight?.toFixed(2)} g/mol</span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-600 font-mono truncate max-w-50">{validation.canonicalSmiles}</span>
        </div>
      )}
      {isInvalid && (
        <p className="text-xs text-red-400 px-1 flex items-center gap-1.5">
          <XCircle className="w-3 h-3 shrink-0" />
          {validation?.error ?? 'Invalid SMILES string'}
        </p>
      )}

      <div className="flex gap-2">
        <button type="button" onClick={onRandomize}
          className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-sm transition shrink-0">
          <Shuffle className="w-3.5 h-3.5" />
          Random
        </button>
        <button type="button" onClick={() => handleSubmit()} disabled={!isValid || loading}
          className="flex-1 flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium transition">
          {loading ? (
            <><Loader2 className="w-4 h-4 animate-spin" />Predicting…</>
          ) : (
            <><Search className="w-4 h-4" />Predict Properties</>
          )}
        </button>
      </div>
    </div>
  );
};
