"""Convert SMILES strings to PyTorch Geometric Data objects."""
import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    import torch
    from torch_geometric.data import Data
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

ATOM_TYPES = [
    'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe',
    'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co',
    'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn',
    'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'misc',
]

NODE_FEAT_DIM = 44 + 12 + 1 + 6 + 1 + 1 + 5 + 3  # = 73
EDGE_FEAT_DIM = 4 + 1 + 1 + 4  # = 10

# Whole-molecule descriptors, concatenated to the pooled graph vector.
#
# Message passing can in principle derive these, but it has to do so from atom
# and bond features through a fixed number of layers. logP in particular is an
# additive atom-contribution model (Crippen), which a 3-layer network with mean
# pooling approximates only loosely. Delaney's original ESOL model was linear
# regression over four descriptors of this kind, so they are a strong prior for
# solubility specifically.
DESCRIPTOR_NAMES = [
    'MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors',
    'NumRotatableBonds', 'RingCount', 'NumAromaticRings', 'FractionCSP3',
    'HeavyAtomCount',
]
GLOBAL_FEAT_DIM = len(DESCRIPTOR_NAMES)  # = 10


def descriptor_features(mol) -> list:
    """Ten cheap RDKit descriptors for one molecule, in DESCRIPTOR_NAMES order.

    Raw and unnormalised. Scales differ by orders of magnitude (MolWt in the
    hundreds, FractionCSP3 in [0, 1]), so the dataset layer z-scores them using
    training-split statistics before they reach the model.
    """
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

    values = [
        Descriptors.MolWt(mol),
        Crippen.MolLogP(mol),
        rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol),
        Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol),
        rdMolDescriptors.CalcNumRings(mol),
        rdMolDescriptors.CalcNumAromaticRings(mol),
        rdMolDescriptors.CalcFractionCSP3(mol),
        mol.GetNumHeavyAtoms(),
    ]
    # RDKit can return nan or inf on pathological inputs; a single one would
    # poison the batch statistics, so clamp here rather than downstream.
    return [float(v) if np.isfinite(v) else 0.0 for v in values]


def one_hot(val, choices, allow_other=True):
    vec = [0] * (len(choices) + (1 if allow_other else 0))
    try:
        idx = choices.index(val)
    except ValueError:
        idx = len(choices) if allow_other else 0
    vec[idx] = 1
    return vec


def atom_features(atom) -> list:
    if not RDKIT_AVAILABLE:
        return [0] * NODE_FEAT_DIM

    from rdkit import Chem
    symbol = atom.GetSymbol()
    degree = atom.GetDegree()
    charge = atom.GetFormalCharge()
    n_hs = atom.GetTotalNumHs()
    in_ring = int(atom.IsInRing())
    aromatic = int(atom.GetIsAromatic())

    hyb_types = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    chiral_types = [
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    ]

    feats = (
        one_hot(symbol, ATOM_TYPES[:-1])       # 44, including misc/other
        + one_hot(degree, list(range(11)))     # 12, including other
        + [charge]                              # 1
        + one_hot(n_hs, list(range(5)))        # 6, including other
        + [in_ring]                             # 1
        + [aromatic]                            # 1
        + one_hot(atom.GetHybridization(), hyb_types, allow_other=False)   # 5
        + one_hot(atom.GetChiralTag(), chiral_types, allow_other=False)    # 3
    )
    return feats


def bond_features(bond) -> list:
    if not RDKIT_AVAILABLE:
        return [0] * EDGE_FEAT_DIM

    from rdkit import Chem
    bond_types = [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    stereo_types = [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
    ]

    feats = (
        one_hot(bond.GetBondType(), bond_types, allow_other=False)   # 4
        + [int(bond.GetIsConjugated())]                               # 1
        + [int(bond.IsInRing())]                                      # 1
        + one_hot(bond.GetStereo(), stereo_types, allow_other=False)  # 4
    )
    return feats


def bond_type_str(bond) -> str:
    from rdkit import Chem
    bt = bond.GetBondType()
    if bt == Chem.rdchem.BondType.SINGLE:
        return 'single'
    elif bt == Chem.rdchem.BondType.DOUBLE:
        return 'double'
    elif bt == Chem.rdchem.BondType.TRIPLE:
        return 'triple'
    else:
        return 'aromatic'


def smiles_to_graph(smiles: str):
    """Convert a SMILES string to a PyG Data object. Returns None on failure."""
    if not RDKIT_AVAILABLE:
        raise RuntimeError('RDKit not installed')
    if not TORCH_AVAILABLE:
        raise RuntimeError('PyTorch not installed')

    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    atom_feats = [atom_features(a) for a in mol.GetAtoms()]
    x = torch.tensor(atom_feats, dtype=torch.float)

    src_list, dst_list, edge_feat_list = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        src_list += [i, j]
        dst_list += [j, i]
        edge_feat_list += [bf, bf]

    if len(src_list) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_feat_list, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.u = torch.tensor([descriptor_features(mol)], dtype=torch.float)  # [1, 10]
    data.smiles = smiles
    return data


def smiles_to_graph_json(smiles: str) -> dict:
    """Return graph as a JSON-serialisable dict for the frontend, without PyG."""
    if not RDKIT_AVAILABLE:
        raise RuntimeError('RDKit not installed')

    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    nodes = []
    for atom in mol.GetAtoms():
        nodes.append({
            'id': atom.GetIdx(),
            'element': atom.GetSymbol(),
            'atomicNumber': atom.GetAtomicNum(),
            'isAromatic': bool(atom.GetIsAromatic()),
            'isInRing': bool(atom.IsInRing()),
            'formalCharge': atom.GetFormalCharge(),
            'importance': 0.5,  # placeholder; updated by explainer
        })

    edges = []
    for bond in mol.GetBonds():
        edges.append({
            'source': bond.GetBeginAtomIdx(),
            'target': bond.GetEndAtomIdx(),
            'bondType': bond_type_str(bond),
            'importance': 0.5,
        })

    return {'nodes': nodes, 'edges': edges}


def get_atom_positions(mol):
    """Optional 3D coordinates via RDKit ETKDG."""
    if not RDKIT_AVAILABLE:
        return None
    from rdkit.Chem import AllChem
    mol_h = AllChem.AddHs(mol)
    res = AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
    if res != 0:
        return None
    conf = mol_h.GetConformer()
    positions = []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        positions.append([pos.x, pos.y, pos.z])
    return positions
