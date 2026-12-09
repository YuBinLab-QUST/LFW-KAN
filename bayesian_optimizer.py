import torch
import numpy as np
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings('ignore')


class BayesianHyperparameterOptimizer:

    def __init__(self, train_loader, val_loader, model_class, fixed_params=None):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_class = model_class
        self.fixed_params = fixed_params or {}
        self.best_params = None
        self.best_score = float('inf')

        self.space = [
            Real(1e-4, 1e-2, name='lr', prior='log-uniform'),
            Integer(32, 128, name='batch_size'),
            Integer(64, 256, name='gcn_hidden_dim'),
            Integer(64, 256, name='cnn_hidden_dim'),
            Integer(128, 512, name='fusion_dim'),
            Integer(4, 6, name='num_fuzzy_rules'),
            Real(0.1, 0.3, name='dropout_rate'),
            Real(1e-6, 1e-3, name='weight_decay')
        ]

        self.optimization_history = []

    def quick_train_evaluate(self, params):
        try:
            lr, batch_size, gcn_hidden_dim, cnn_hidden_dim, fusion_dim, \
                num_fuzzy_rules, dropout_rate, weight_decay = params

            model_params = self.fixed_params.copy()
            model_params.update({
                'gcn_hidden_dim': gcn_hidden_dim,
                'cnn_hidden_dim': cnn_hidden_dim,
                'fusion_dim': fusion_dim,
                'num_fuzzy_rules': num_fuzzy_rules,
                'num_fuzzy_rules_protein': num_fuzzy_rules
            })

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = self.model_class(**model_params).to(device)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )

            criterion = torch.nn.MSELoss()

            model.train()
            for epoch in range(5):
                epoch_loss = 0
                for batch in self.train_loader:
                    drug_graph, protein_feats, affinity, chemberta_feats, esm2_feats = batch

                    drug_graph = drug_graph.to(device)
                    protein_feats = protein_feats.to(device)
                    chemberta_feats = chemberta_feats.to(device)
                    esm2_feats = esm2_feats.to(device)
                    affinity = affinity.to(device)

                    optimizer.zero_grad()
                    pred = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
                    loss = criterion(pred, affinity)

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    epoch_loss += loss.item()

            model.eval()
            val_predictions = []
            val_true = []

            with torch.no_grad():
                for batch in self.val_loader:
                    drug_graph, protein_feats, affinity, chemberta_feats, esm2_feats = batch

                    drug_graph = drug_graph.to(device)
                    protein_feats = protein_feats.to(device)
                    chemberta_feats = chemberta_feats.to(device)
                    esm2_feats = esm2_feats.to(device)

                    pred = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
                    val_predictions.extend(pred.cpu().numpy())
                    val_true.extend(affinity.numpy())

            val_rmse = np.sqrt(mean_squared_error(val_true, val_predictions))

            self.optimization_history.append({
                'params': params,
                'rmse': val_rmse
            })

            print(f"Params: {params}, RMSE: {val_rmse:.4f}")

            return val_rmse

        except Exception as e:
            print(f"Training failed: {e}")
            return float('inf')

    def optimize(self, n_calls=20, random_starts=5):
        print("Starting Bayesian hyperparameter optimization...")

        @use_named_args(self.space)
        def objective(**params):
            param_list = [
                params['lr'],
                params['batch_size'],
                params['gcn_hidden_dim'],
                params['cnn_hidden_dim'],
                params['fusion_dim'],
                params['num_fuzzy_rules'],
                params['dropout_rate'],
                params['weight_decay']
            ]
            return self.quick_train_evaluate(param_list)

        result = gp_minimize(
            func=objective,
            dimensions=self.space,
            n_calls=n_calls,
            random_state=42,
            verbose=True,
            n_random_starts=random_starts
        )

        self.best_params = {
            'lr': result.x[0],
            'batch_size': int(result.x[1]),
            'gcn_hidden_dim': int(result.x[2]),
            'cnn_hidden_dim': int(result.x[3]),
            'fusion_dim': int(result.x[4]),
            'num_fuzzy_rules': int(result.x[5]),
            'dropout_rate': result.x[6],
            'weight_decay': result.x[7]
        }

        self.best_score = result.fun

        print(f"\nBayesian optimization completed!")
        print(f"Best validation RMSE: {self.best_score:.4f}")
        print(f"Best parameters: {self.best_params}")

        return self.best_params

    def get_optimization_history(self):
        return self.optimization_history