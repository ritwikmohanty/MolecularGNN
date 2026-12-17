/** Mirrors backend/api.py /examples; each SMILES is checked to parse in the backend tests. */
export const EXAMPLES = [
  { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(C)c(=O)n2C', formula: 'C8H10N4O2' },
  { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O', formula: 'C9H8O4' },
  { name: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1', formula: 'C8H9NO2' },
  { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', formula: 'C13H18O2' },
  { name: 'Dopamine', smiles: 'NCCc1ccc(O)c(O)c1', formula: 'C8H11NO2' },
  { name: 'Serotonin', smiles: 'NCCc1c[nH]c2ccc(O)cc12', formula: 'C10H12N2O' },
  { name: 'Benzene', smiles: 'c1ccccc1', formula: 'C6H6' },
  { name: 'Ethanol', smiles: 'CCO', formula: 'C2H6O' },
  { name: 'Penicillin G', smiles: 'CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O', formula: 'C16H18N2O4S' },
  { name: 'Morphine', smiles: 'CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5', formula: 'C17H19NO3' },
];
