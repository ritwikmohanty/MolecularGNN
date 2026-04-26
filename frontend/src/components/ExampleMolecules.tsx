import React from 'react';

const EXAMPLES = [
  { name: 'Caffeine', smiles: 'Cn1cnc2c1c(=O)n(C)c(=O)n2C', formula: 'C₈H₁₀N₄O₂' },
  { name: 'Aspirin', smiles: 'CC(=O)Oc1ccccc1C(=O)O', formula: 'C₉H₈O₄' },
  { name: 'Paracetamol', smiles: 'CC(=O)Nc1ccc(O)cc1', formula: 'C₈H₉NO₂' },
  { name: 'Ibuprofen', smiles: 'CC(C)Cc1ccc(cc1)C(C)C(=O)O', formula: 'C₁₃H₁₈O₂' },
  { name: 'Dopamine', smiles: 'NCCc1ccc(O)c(O)c1', formula: 'C₈H₁₁NO₂' },
  { name: 'Serotonin', smiles: 'NCCc1c[nH]c2ccc(O)cc12', formula: 'C₁₀H₁₂N₂O' },
  { name: 'Benzene', smiles: 'c1ccccc1', formula: 'C₆H₆' },
  { name: 'Ethanol', smiles: 'CCO', formula: 'C₂H₆O' },
  { name: 'Penicillin G', smiles: 'CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O', formula: 'C₁₆H₁₈N₂O₄S' },
  { name: 'Morphine', smiles: 'OC1=CC=C2CC3N(CCC34CCc5c4cc(O)c(c5)-c2c1)C', formula: 'C₁₇H₁₉NO₃' },
];

interface Props {
  onSelect: (smiles: string) => void;
}

export const ExampleMolecules: React.FC<Props> = ({ onSelect }) => {
  return (
    <div>
      <label className="block text-xs font-medium text-slate-400 uppercase tracking-wider mb-2">
        Example Molecules
      </label>
      <div className="flex gap-2 overflow-x-auto pb-1">
        {EXAMPLES.map((mol) => (
          <button
            key={mol.name}
            onClick={() => onSelect(mol.smiles)}
            className="flex-shrink-0 flex flex-col items-start px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 hover:border-slate-500 text-left transition"
          >
            <span className="text-sm text-slate-200 whitespace-nowrap">{mol.name}</span>
            <span className="text-xs text-slate-500">{mol.formula}</span>
          </button>
        ))}
      </div>
    </div>
  );
};

export { EXAMPLES };
