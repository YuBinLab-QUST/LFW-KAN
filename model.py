import torch
import torch.nn as nn
import torch.nn.functional as F
from drug_encoder import MolecularFuzzyGCN
from protein_encoder import ProteinFuzzyCNN
from WaveletKAN import WaveletKAN


class SimpleDTAModel(nn.Module):

    def __init__(self,
                 atom_dim=78,
                 gcn_hidden_dim=128,
                 chemberta_dim=768,
                 gcn_out_dim=128,
                 num_fuzzy_rules=5,
                 protein_dim=26,
                 cnn_hidden_dim=128,
                 cnn_out_dim=128,
                 num_fuzzy_rules_protein=5,
                 esm2_dim=1280,
                 esm2_proj_dim=128,
                 fusion_dim=256):
        super().__init__()

        self.mol_gcn = MolecularFuzzyGCN(
            node_dim=atom_dim,
            hidden_dim=gcn_hidden_dim,
            chemberta_dim=chemberta_dim,
            gcn_out_dim=gcn_out_dim,
            num_fuzzy_rules=num_fuzzy_rules
        )

        self.protein_cnn = ProteinFuzzyCNN(
            protein_dim,
            cnn_hidden_dim,
            cnn_out_dim,
            num_fuzzy_rules=num_fuzzy_rules_protein
        )

        self.esm2_proj = nn.Sequential(
            nn.Linear(esm2_dim, esm2_proj_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(esm2_proj_dim, esm2_proj_dim)
        )


        total_input_dim = gcn_out_dim + cnn_out_dim + esm2_proj_dim
        self.fusion_kan = WaveletKAN(width=[total_input_dim, fusion_dim, fusion_dim // 2, 1])

    def forward(self, drug_graph_data, protein_feats, chemberta_feats, esm2_feats=None):
        if drug_graph_data.x.dim() == 1:
            drug_graph_data.x = drug_graph_data.x.unsqueeze(-1)

        mol_gcn_feats = self.mol_gcn(
            drug_graph_data.x,
            drug_graph_data.edge_index,
            drug_graph_data.batch,
            chemberta_feats
        )

        protein_cnn_feats = self.protein_cnn(protein_feats)

        if esm2_feats is not None:
            esm2_proj_feats = self.esm2_proj(esm2_feats)
        else:
            batch_size = protein_cnn_feats.size(0)
            esm2_proj_feats = torch.zeros(batch_size, self.esm2_proj[-1].out_features,
                                          device=protein_cnn_feats.device)

        combined = torch.cat([mol_gcn_feats, protein_cnn_feats, esm2_proj_feats], dim=1)

        # dta
        affinity = self.fusion_kan(combined)
        return affinity.squeeze()

        # dti
        # logits = self.fusion_kan(combined)
        # return logits

