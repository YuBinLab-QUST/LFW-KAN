import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyConv1d(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, num_fuzzy_rules=5, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_fuzzy_rules = num_fuzzy_rules

        self.fuzzy_centers = nn.Parameter(torch.randn(num_fuzzy_rules, 1))
        self.fuzzy_widths = nn.Parameter(torch.ones(num_fuzzy_rules, 1))

        self.conv_weights = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
            for _ in range(num_fuzzy_rules)
        ])

        self.rule_weights = nn.Linear(in_channels, num_fuzzy_rules)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.fuzzy_centers, mean=0, std=0.1)
        nn.init.ones_(self.fuzzy_widths)
        for conv in self.conv_weights:
            nn.init.xavier_uniform_(conv.weight)
        nn.init.xavier_uniform_(self.rule_weights.weight)
        if self.rule_weights.bias is not None:
            nn.init.zeros_(self.rule_weights.bias)

    def compute_fuzzy_membership(self, x):
        batch_size, in_channels, seq_len = x.shape

        x_mean = x.mean(dim=2, keepdim=True)
        x_std = x.std(dim=2, keepdim=True)

        features = torch.cat([x_mean, x_std], dim=2)
        features = features.mean(dim=1)

        centers = self.fuzzy_centers.unsqueeze(0).expand(batch_size, -1, -1)
        widths = self.fuzzy_widths.unsqueeze(0).expand(batch_size, -1, -1)

        features_expanded = features.unsqueeze(1).expand(-1, self.num_fuzzy_rules, -1)

        distance = torch.norm(features_expanded - centers, dim=2, keepdim=True)

        membership = torch.exp(-distance ** 2 / (2 * widths ** 2 + 1e-8))
        membership = membership.squeeze(-1)

        return membership

    def forward(self, x):

        batch_size, in_channels, seq_len = x.shape

        membership = self.compute_fuzzy_membership(x)

        # 计算规则权重
        global_features = x.mean(dim=2)
        rule_weights = F.softmax(self.rule_weights(global_features), dim=1)

        outputs = []
        for i in range(self.num_fuzzy_rules):
            rule_output = self.conv_weights[i](x)

            rule_membership = membership[:, i]
            rule_membership = rule_membership.view(batch_size, 1, 1)

            weighted_output = rule_output * rule_membership
            outputs.append(weighted_output.unsqueeze(-1))

        outputs = torch.cat(outputs, dim=-1)

        rule_weights_expanded = rule_weights.unsqueeze(1).unsqueeze(1)
        weighted_output = (outputs * rule_weights_expanded).sum(dim=-1)

        return weighted_output


class ProteinFuzzyCNN(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels, kernel_sizes=[3, 5, 7], num_fuzzy_rules=3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.num_fuzzy_rules = num_fuzzy_rules

        for k in kernel_sizes:
            self.convs.append(
                nn.Sequential(
                    FuzzyConv1d(in_channels, hidden_channels, k, num_fuzzy_rules, padding=k // 2),
                    nn.LeakyReLU(),
                    nn.AdaptiveMaxPool1d(1)
                )
            )

        total_out = hidden_channels * len(kernel_sizes)
        self.out_proj = nn.Linear(total_out, out_channels)

        self.ln = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = x.transpose(1, 2)

        conv_outputs = []
        for conv in self.convs:
            out = conv(x)
            out = out.squeeze(-1)
            out = self.ln(out)
            out = self.dropout(out)
            conv_outputs.append(out)

        x = torch.cat(conv_outputs, dim=1)
        x = self.out_proj(x)

        return x


ProteinCNN = ProteinFuzzyCNN
__all__ = ['ProteinFuzzyCNN', 'ProteinCNN', 'FuzzyConv1d']