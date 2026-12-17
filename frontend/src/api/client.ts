import axios from 'axios';
import type {
 PredictionRequest,
 PredictionResponse,
 ValidationResponse,
 ExampleMolecule,
 ModelInfo,
} from '../types/molecule';

// Base URL is configurable so the app can point at a deployed backend.
// Set VITE_API_URL at build/dev time; defaults to the local dev server.
const API_URL: string = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '');
export const IS_LOCAL_API = /^https?:\/\/(localhost|127\.0\.0\.1)(:|\/|$)/.test(API_URL);

const api = axios.create({
 baseURL: API_URL,
 // A free-tier host sleeps when idle and can take about a minute to wake.
 timeout: 90000,
});

/** Fire-and-forget request so a sleeping API host starts waking while the page loads. */
export const warmUp = (): void => {
 api.get('/health', { timeout: 90000 }).catch(() => undefined);
};

export const predictMolecule = (req: PredictionRequest): Promise<PredictionResponse> =>
 api.post('/predict', req).then((r) => r.data);

export const validateSmiles = (smiles: string): Promise<ValidationResponse> =>
 api.post('/validate-smiles', { smiles }).then((r) => r.data);

export const getExamples = (): Promise<ExampleMolecule[]> =>
 api.get('/examples').then((r) => r.data);

export const getModels = (): Promise<ModelInfo[]> =>
 api.get('/models').then((r) => r.data);
