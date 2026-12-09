import networkx as nx
from rdkit import Chem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig
from tqdm import tqdm
import os.path as osp
import numpy as np
import torch
import pandas as pd
from torch_geometric.data import InMemoryDataset
from torch_geometric import data as DATA
from rdkit import Chem
from rdkit.Chem import MolFromSmiles


def safe_normalize(x):
    if x.max() - x.min() > 1e-6:  # 避免除零错误
        return (x - x.min()) / (x.max() - x.min())
    else:
        return torch.zeros_like(x)


fdef_name = osp.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
chem_feature_factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)


class PreDataset(InMemoryDataset):

    def __init__(self, root, train=True, transform=None, pre_transform=None, pre_filter=None):
        super().__init__(root, transform, pre_transform, pre_filter)
        if train:
            self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)
        else:
            self.data, self.slices = torch.load(self.processed_paths[1], weights_only=False)

    @property
    def raw_file_names(self):
        return ['datatrain.csv', 'datavalid.csv', 'datatest.csv']

    @property
    def processed_file_names(self):
        return ['processed_data_train.pt', 'processed_data_valid.pt', 'processed_data_test.pt']


    def process_data(self, data_path, graph_dict):
        df = pd.read_csv(data_path)

        data_list = []
        for i, row in df.iterrows():
            smi = row['SMILES']
            sequence = row['Protein']
            label = row['Y']

            x, edge_index, edge_attr = graph_dict[smi]

            # Get Labels
            try:
                data = DATA.Data(
                    x=x,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=torch.FloatTensor([label]),
                )
            except:
                print("unable to process: ", smi)

            data_list.append(data)

        return data_list

    def process(self):
        df_train = pd.read_csv(self.raw_paths[0])
        df_valid = pd.read_csv(self.raw_paths[1])
        df_test = pd.read_csv(self.raw_paths[2])
        df = pd.concat([df_train, df_valid, df_test])

        smiles = df['SMILES'].unique()
        graph_dict = dict()
        for smile in tqdm(smiles, total=len(smiles)):
            mol = Chem.MolFromSmiles(smile)
            g = self.mol2graph(mol)
            graph_dict[smile] = g

        train_list = self.process_data(self.raw_paths[0], graph_dict)
        valid_list = self.process_data(self.raw_paths[1], graph_dict)
        test_list = self.process_data(self.raw_paths[2], graph_dict)

        if self.pre_filter is not None:
            train_list = [train for train in train_list if self.pre_filter(train)]
            valid_list = [valid for valid in valid_list if self.pre_filter(valid)]
            test_list = [test for test in test_list if self.pre_filter(test)]

        if self.pre_transform is not None:
            train_list = [self.pre_transform(train) for train in train_list]
            valid_list = [self.pre_transform(valid) for valid in valid_list]
            test_list = [self.pre_transform(test) for test in test_list]

        print('Graph construction finish. Saving to file.')

        data, slices = self.collate(train_list)
        # save preprocessed train data:
        torch.save((data, slices), self.processed_paths[0])

        data, slices = self.collate(valid_list)
        # save preprocessed valid data:
        torch.save((data, slices), self.processed_paths[1])

        data, slices = self.collate(test_list)
        # save preprocessed test data:
        torch.save((data, slices), self.processed_paths[2])

    def one_of_k_encoding(self, x, allowable_set):
        if x not in allowable_set:
            raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
        return [x == s for s in allowable_set]

    def one_of_k_encoding_unk(self, x, allowable_set):
        """Maps inputs not in the allowable set to the last element."""
        if x not in allowable_set:
            x = allowable_set[-1]
        return [x == s for s in allowable_set]

    def get_nodes(self, g):
        feat = []
        for n, d in g.nodes(data=True):
            # 41维原子特征（基于compound_process.py中的atom_features函数）
            h_t = []

            # 1. 原子符号 - 17维
            symbol = ['C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B', 'Si', 'Fe', 'Zn', 'Cu', 'Mn', 'Mo', 'other']
            h_t += self.one_of_k_encoding_unk(d['a_type'], symbol)

            # 2. 度数 - 7维
            degree = [0, 1, 2, 3, 4, 5, 6]
            h_t += self.one_of_k_encoding(d.get('degree', 0), degree)

            # 3. 形式电荷和自由基电子数 - 2维
            h_t.append(d.get('FormalCharge', 0))
            h_t.append(d.get('NumRadicalElectrons', 0))

            # 4. 杂化类型 - 6维
            hybridizationType = [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
                'other'
            ]
            h_t += self.one_of_k_encoding_unk(d.get('hybridization', 'other'), hybridizationType)

            # 5. 芳香性 - 1维
            h_t.append(int(d.get('aromatic', False)))

            # 6. 氢原子数量 - 5维
            h_t += self.one_of_k_encoding_unk(d.get('num_h', 0), [0, 1, 2, 3, 4])

            # 7. 手性特征 - 3维
            try:
                # 尝试获取手性信息
                chiral_tag = d.get('chiral_tag', Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
                h_t += self.one_of_k_encoding_unk(
                    chiral_tag,
                    [Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                     Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW]
                ) + [chiral_tag != Chem.rdchem.ChiralType.CHI_UNSPECIFIED]
            except:
                h_t += [False, False, False]

            feat.append((n, h_t))

        feat.sort(key=lambda item: item[0])
        node_attr = torch.FloatTensor([item[1] for item in feat])

        return node_attr

    def get_edges(self, g):
        e = {}
        for n1, n2, d in g.edges(data=True):
            # 边特征 - 6维
            e_t = [int(d['b_type'] == x)
                   for x in (Chem.rdchem.BondType.SINGLE,
                             Chem.rdchem.BondType.DOUBLE,
                             Chem.rdchem.BondType.TRIPLE,
                             Chem.rdchem.BondType.AROMATIC)]

            e_t.append(int(d['IsConjugated'] == False))
            e_t.append(int(d['IsConjugated'] == True))
            e[(n1, n2)] = e_t

        if len(e) == 0:
            return torch.LongTensor([[0], [0]]), torch.FloatTensor([[0, 0, 0, 0, 0, 0]])

        edge_index = torch.LongTensor(list(e.keys())).transpose(0, 1)
        edge_attr = torch.FloatTensor(list(e.values()))
        return edge_index, edge_attr

    def mol2graph(self, mol):
        if mol is None:
            return None
        feats = chem_feature_factory.GetFeaturesForMol(mol)
        g = nx.DiGraph()

        # 创建节点
        for i in range(mol.GetNumAtoms()):
            atom_i = mol.GetAtomWithIdx(i)
            g.add_node(i,
                       a_type=atom_i.GetSymbol(),
                       degree=atom_i.GetDegree(),
                       a_num=atom_i.GetAtomicNum(),
                       acceptor=0,
                       donor=0,
                       aromatic=atom_i.GetIsAromatic(),
                       hybridization=atom_i.GetHybridization(),
                       num_h=atom_i.GetTotalNumHs(),
                       ExplicitValence=atom_i.GetExplicitValence(),
                       FormalCharge=atom_i.GetFormalCharge(),
                       ImplicitValence=atom_i.GetImplicitValence(),
                       NumExplicitHs=atom_i.GetNumExplicitHs(),
                       NumRadicalElectrons=atom_i.GetNumRadicalElectrons(),
                       in_ring=atom_i.IsInRing(),
                       chiral_tag=atom_i.GetChiralTag()
                       )

        # 处理氢键特征
        for i in range(len(feats)):
            if feats[i].GetFamily() == 'Donor':
                node_list = feats[i].GetAtomIds()
                for n in node_list:
                    g.nodes[n]['donor'] = 1
            elif feats[i].GetFamily() == 'Acceptor':
                node_list = feats[i].GetAtomIds()
                for n in node_list:
                    g.nodes[n]['acceptor'] = 1

        # 创建边
        for i in range(mol.GetNumAtoms()):
            for j in range(mol.GetNumAtoms()):
                e_ij = mol.GetBondBetweenAtoms(i, j)
                if e_ij is not None:
                    g.add_edge(i, j,
                               b_type=e_ij.GetBondType(),
                               IsConjugated=int(e_ij.GetIsConjugated()),
                               )

        node_attr = self.get_nodes(g)
        edge_index, edge_attr = self.get_edges(g)

        return node_attr, edge_index, edge_attr


if __name__ == "__main__":
    PreDataset('../data/human')

