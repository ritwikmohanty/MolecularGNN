import { useCallback, useRef, useState } from 'react';
import axios from 'axios';
import { IS_LOCAL_API, predictMolecule } from '../api/client';
import type { PredictionRequest, PredictionResponse } from '../types/molecule';

type Status = 'idle' | 'loading' | 'success' | 'error';

interface PredictionState {
  status: Status;
  /** The last successful response; kept while a new request is in flight. */
  data: PredictionResponse | null;
  /** The request that produced `data`. */
  request: PredictionRequest | null;
  error: string | null;
}

export function describeApiError(err: unknown): string {
  if (axios.isAxiosError(err)) {
    if (!err.response) {
      return IS_LOCAL_API
        ? 'The prediction API is not reachable. Start it on port 8000 and try again.'
        : 'The prediction API is not reachable. It may be waking up after being idle; try again in a minute.';
    }
    const detail = (err.response.data as { detail?: unknown } | undefined)?.detail;
    if (typeof detail === 'string') return detail;
    return `The API answered with status ${err.response.status}.`;
  }
  return err instanceof Error ? err.message : 'The prediction failed for an unknown reason.';
}

export const usePrediction = () => {
  const [state, setState] = useState<PredictionState>({ status: 'idle', data: null, request: null, error: null });
  const latest = useRef(0);

  const predict = useCallback(async (req: PredictionRequest) => {
    const ticket = ++latest.current;
    setState((s) => ({ ...s, status: 'loading', error: null }));
    try {
      const data = await predictMolecule(req);
      if (ticket !== latest.current) return; // a newer request superseded this one
      setState({ status: 'success', data, request: req, error: null });
    } catch (err: unknown) {
      if (ticket !== latest.current) return;
      setState((s) => ({ ...s, status: 'error', error: describeApiError(err) }));
    }
  }, []);

  return { ...state, predict };
};
