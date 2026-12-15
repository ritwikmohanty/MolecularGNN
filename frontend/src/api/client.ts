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
const api = axios.create({
 baseURL: import.meta.env.VITE_API_URL ?? 'http://localhost:8000',
 timeout: 30000,
});

export const predictMolecule = (req: PredictionRequest): Promise<PredictionResponse> =>
 api.post('/predict', req).then((r) => r.data);

export const validateSmiles = (smiles: string): Promise<ValidationResponse> =>
 api.post('/validate-smiles', { smiles }).then((r) => r.data);

export const getExamples = (): Promise<ExampleMolecule[]> =>
 api.get('/examples').then((r) => r.data);

export const getModels = (): Promise<ModelInfo[]> =>
 api.get('/models').then((r) => r.data);
