import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool


class FuzzyGCNConv(nn.Module):

    def __init__(self, in_channels, out_channels, num_fuzzy_rules=5):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_fuzzy_rules = num_fuzzy_rules

        self.fuzzy_centers = nn.Parameter(torch.randn(num_fuzzy_rules, in_channels))
        self.fuzzy_widths = nn.Parameter(torch.ones(num_fuzzy_rules, in_channels))

        self.gcn_weights = nn.ModuleList([
            nn.Linear(in_channels, out_channels, bias=False)
            for _ in range(num_fuzzy_rules)
        ])

        self.rule_weights = nn.Linear(in_channels, num_fuzzy_rules)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fuzzy_centers)
        nn.init.ones_(self.fuzzy_widths)
        for gcn in self.gcn_weights:
            nn.init.xavier_uniform_(gcn.weight)
        nn.init.xavier_uniform_(self.rule_weights.weight)

    def compute_fuzzy_membership(self, x):
        num_nodes, feat_dim = x.shape

        x_expanded = x.unsqueeze(1)
        centers_expanded = self.fuzzy_centers.unsqueeze(0)
        widths_expanded = self.fuzzy_widths.unsqueeze(0)

        distance = (x_expanded - centers_expanded) ** 2
        membership = torch.exp(
            -distance / (2 * widths_expanded ** 2 + 1e-8))

        membership = membership.mean(dim=-1)

        return membership

    def forward(self, x, edge_index):


        num_nodes, feat_dim = x.shape

        membership = self.compute_fuzzy_membership(x)

        rule_weights = F.softmax(self.rule_weights(x), dim=-1)

        outputs = []
        for i in range(self.num_fuzzy_rules):
            rule_membership = membership[:, i]
            weighted_x = x * rule_membership.unsqueeze(-1)

            rule_output = self.gcn_weights[i](weighted_x)
            outputs.append(rule_output.unsqueeze(-1))

        outputs = torch.cat(outputs, dim=-1)

        rule_weights_expanded = rule_weights.unsqueeze(1)
        weighted_output = (outputs * rule_weights_expanded).sum(dim=-1)

        return weighted_output


class MolecularFuzzyGCN(nn.Module):

    def __init__(self, node_dim, hidden_dim, chemberta_dim, gcn_out_dim, num_fuzzy_rules=5):
        super().__init__()

        self.fuzzy_conv1 = FuzzyGCNConv(node_dim, hidden_dim, num_fuzzy_rules)
        self.fuzzy_conv2 = FuzzyGCNConv(hidden_dim, hidden_dim, num_fuzzy_rules)

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.fc_chemberta = nn.Linear(chemberta_dim, hidden_dim)

        self.fc_out = nn.Linear(hidden_dim * 2, gcn_out_dim)

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index, batch, chemberta_feat):
        x = self.fuzzy_conv1(x, edge_index)
        x = F.relu(x)
        x = self.ln1(x)
        x = self.dropout(x)

        x = self.fuzzy_conv2(x, edge_index)
        x = F.relu(x)
        x = self.ln2(x)


        attn_weights = self.attention(x)
        attn_weights = F.softmax(attn_weights, dim=0)

        graph_representation = (x * attn_weights).sum(dim=0, keepdim=True)

        graph_pooled = global_mean_pool(x, batch)

        if graph_representation.size(0) != chemberta_feat.size(0):
            graph_representation = graph_pooled

        chemberta_feat = self.fc_chemberta(chemberta_feat)
        chemberta_feat = F.relu(chemberta_feat)

        combined = torch.cat([graph_representation, chemberta_feat], dim=1)
        out = self.fc_out(combined)

        return out


MolecularGCN = MolecularFuzzyGCN
__all__ = ['MolecularFuzzyGCN', 'MolecularGCN']