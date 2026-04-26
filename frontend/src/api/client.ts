import axios from 'axios';
import type {
  PredictionRequest,
  PredictionResponse,
  ValidationResponse,
  ExampleMolecule,
  ModelInfo,
} from '../types/molecule';

const api = axios.create({
  baseURL: 'http://localhost:8000',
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
