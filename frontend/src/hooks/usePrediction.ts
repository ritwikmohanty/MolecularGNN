import { useState, useRef, useCallback } from 'react';
import axios from 'axios';
import { predictMolecule } from '../api/client';
import type { PredictionRequest, PredictionResponse } from '../types/molecule';

type Status = 'idle' | 'loading' | 'success' | 'error';

interface PredictionState {
  status: Status;
  data: PredictionResponse | null;
  error: string | null;
}

export const usePrediction = () => {
  const [state, setState] = useState<PredictionState>({
    status: 'idle',
    data: null,
    error: null,
  });
  const abortRef = useRef<AbortController | null>(null);

  const predict = useCallback(async (req: PredictionRequest) => {
    if (abortRef.current) abortRef.current.abort();
    abortRef.current = new AbortController();

    setState({ status: 'loading', data: null, error: null });

    try {
      const data = await predictMolecule(req);
      setState({ status: 'success', data, error: null });
    } catch (err: unknown) {
      if (axios.isCancel(err)) return;
      const msg =
        err instanceof Error
          ? err.message
          : 'Prediction failed. Is the backend running?';
      setState({ status: 'error', data: null, error: msg });
    }
  }, []);

  return { ...state, predict };
};
