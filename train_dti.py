import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import warnings
import pickle
from datetime import datetime
from tqdm import tqdm
from itertools import repeat
from torch_geometric.data import Data, Batch
import sys
import random

sys.path.append('.')
from model import SimpleDTAModel
from metrics_dti import get_all_metrics, get_auc, print_metrics

warnings.filterwarnings('ignore')


class BayesianHyperparameterOptimizerDTI:

    def __init__(self, train_loader, val_loader, model_class, fixed_params=None):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_class = model_class
        self.fixed_params = fixed_params or {}

        self.best_params = {
            'lr': 1e-4,
            'batch_size': 64,
            'gcn_hidden_dim': 128,
            'cnn_hidden_dim': 128,
            'fusion_dim': 256,
            'num_fuzzy_rules': 5,
            'weight_decay': 1e-4
        }
        self.best_score = -1.0

        self.space = {
            'lr': (1e-5, 1e-2),
            'batch_size': (32, 256),
            'gcn_hidden_dim': (32, 256),
            'cnn_hidden_dim': (32, 256),
            'fusion_dim': (128, 512),
            'num_fuzzy_rules': (2, 10),
            'weight_decay': (1e-6, 1e-2),
        }

        self.optimization_history = []

    def random_search_point(self):
        params = {}
        for param_name, (min_val, max_val) in self.space.items():
            if isinstance(min_val, int) and isinstance(max_val, int):
                params[param_name] = random.randint(min_val, max_val)
            else:
                if param_name == 'lr' or param_name == 'weight_decay':
                    log_min = np.log10(min_val)
                    log_max = np.log10(max_val)
                    value = 10 ** random.uniform(log_min, log_max)
                    params[param_name] = float(f"{value:.6f}")
                else:
                    params[param_name] = random.uniform(min_val, max_val)
        return params

    def quick_train_evaluate(self, params):
        try:
            model_params = self.fixed_params.copy()
            model_params.update({
                'gcn_hidden_dim': int(params['gcn_hidden_dim']),
                'cnn_hidden_dim': int(params['cnn_hidden_dim']),
                'fusion_dim': int(params['fusion_dim']),
                'num_fuzzy_rules': int(params['num_fuzzy_rules']),
                'num_fuzzy_rules_protein': int(params['num_fuzzy_rules'])
            })

            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = self.model_class(**model_params).to(device)

            def init_weights(m):
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
                elif isinstance(m, nn.Conv1d):
                    nn.init.xavier_uniform_(m.weight)

            model.apply(init_weights)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=params['lr'],
                weight_decay=params['weight_decay']
            )

            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=5,
                T_mult=2,
                eta_min=1e-6
            )

            criterion = nn.BCEWithLogitsLoss()
            best_val_auc = 0.0

            model.train()
            for epoch in range(10):
                epoch_loss = 0
                num_batches = 0

                for batch in self.train_loader:
                    drug_graph, protein_feats, labels, chemberta_feats, esm2_feats = batch

                    drug_graph = drug_graph.to(device)
                    protein_feats = protein_feats.to(device)
                    chemberta_feats = chemberta_feats.to(device)
                    esm2_feats = esm2_feats.to(device)
                    labels = labels.to(device)

                    optimizer.zero_grad()
                    logits = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
                    loss = criterion(logits, labels.unsqueeze(1))

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

                    epoch_loss += loss.item()
                    num_batches += 1

                    if num_batches >= 20:
                        break


                scheduler.step()


            model.eval()
            all_labels = []
            all_probs = []

            with torch.no_grad():
                num_batches = 0
                for batch in self.val_loader:
                    drug_graph, protein_feats, labels, chemberta_feats, esm2_feats = batch

                    drug_graph = drug_graph.to(device)
                    protein_feats = protein_feats.to(device)
                    chemberta_feats = chemberta_feats.to(device)
                    esm2_feats = esm2_feats.to(device)

                    logits = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
                    probs = torch.sigmoid(logits)

                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy().flatten())

                    num_batches += 1
                    if num_batches >= 10:
                        break


            try:
                val_auc = get_auc(all_labels, all_probs)
            except:
                val_auc = 0.0

            if val_auc == 0:
                y_pred_binary = (np.array(all_probs) >= 0.5).astype(int)
                y_true = np.array(all_labels)
                if len(np.unique(y_true)) > 1:
                    from sklearn.metrics import accuracy_score
                    val_auc = accuracy_score(y_true, y_pred_binary)
                else:
                    val_auc = 0.5

            result = params.copy()
            result['val_auc'] = val_auc
            self.optimization_history.append(result)

            print(f"Parameter evaluation: lr={params['lr']:.6f}, wd={params['weight_decay']:.6f}, "
                  f"bs={int(params['batch_size'])}, gcn_h={int(params['gcn_hidden_dim'])}, "
                  f"cnn_h={int(params['cnn_hidden_dim'])}, fusion={int(params['fusion_dim'])}, "
                  f"rules={int(params['num_fuzzy_rules'])}, AUC={val_auc:.4f}")

            return val_auc

        except Exception as e:
            print(f"Parameter evaluation failed: {e}")
            return 0.0

    def optimize(self, n_calls=15, random_starts=5):
        print("Starting hyperparameter optimization...")

        print("Phase 1: Random search...")
        random_points = []
        for i in range(random_starts):
            print(f"\nRandom search point {i + 1}/{random_starts}:")
            params = self.random_search_point()
            score = self.quick_train_evaluate(params)
            random_points.append((params, score))

            if score > self.best_score:
                self.best_score = score
                self.best_params = params.copy()


        if self.best_score <= 0:
            self.best_params = random_points[0][0]
            self.best_score = random_points[0][1]

        print(f"\nPhase 2: Local exploration (based on best point: AUC={self.best_score:.4f})...")

        for i in range(n_calls - random_starts):
            print(f"\nLocal exploration {i + 1}/{n_calls - random_starts}:")

            new_params = self.best_params.copy()

            for param_name, (min_val, max_val) in self.space.items():
                if param_name in ['batch_size', 'gcn_hidden_dim', 'cnn_hidden_dim',
                                  'fusion_dim', 'num_fuzzy_rules']:
                    base_val = int(new_params[param_name])
                    perturbation = random.randint(-int((max_val - min_val) * 0.2),
                                                  int((max_val - min_val) * 0.2))
                    new_val = max(min_val, min(max_val, base_val + perturbation))
                    new_params[param_name] = new_val
                else:
                    base_val = new_params[param_name]
                    if param_name == 'lr' or param_name == 'weight_decay':
                        log_base = np.log10(base_val)
                        perturbation = random.uniform(-0.5, 0.5)
                        new_log = max(np.log10(min_val),
                                      min(np.log10(max_val), log_base + perturbation))
                        new_params[param_name] = 10 ** new_log
                    else:
                        perturbation = random.uniform(-0.2, 0.2) * (max_val - min_val)
                        new_val = max(min_val, min(max_val, base_val + perturbation))
                        new_params[param_name] = new_val

            score = self.quick_train_evaluate(new_params)

            if score > self.best_score:
                print(f"Found better parameters! New AUC: {score:.4f} (old: {self.best_score:.4f})")
                self.best_score = score
                self.best_params = new_params.copy()

        print(f"\nPhase 3: Fine-tuning the best parameters...")
        final_refinements = 3
        for i in range(final_refinements):
            print(f"\nFine-tuning {i + 1}/{final_refinements}:")

            refined_params = self.best_params.copy()
            for param_name, (min_val, max_val) in self.space.items():
                if param_name in ['batch_size', 'gcn_hidden_dim', 'cnn_hidden_dim',
                                  'fusion_dim', 'num_fuzzy_rules']:
                    base_val = int(refined_params[param_name])
                    perturbation = random.randint(-int((max_val - min_val) * 0.05),
                                                  int((max_val - min_val) * 0.05))
                    new_val = max(min_val, min(max_val, base_val + perturbation))
                    refined_params[param_name] = new_val
                elif param_name == 'lr' or param_name == 'weight_decay':
                    log_base = np.log10(refined_params[param_name])
                    perturbation = random.uniform(-0.1, 0.1)
                    new_log = max(np.log10(min_val),
                                  min(np.log10(max_val), log_base + perturbation))
                    refined_params[param_name] = 10 ** new_log

            score = self.quick_train_evaluate(refined_params)

            if score > self.best_score:
                print(f"Fine-tuning succeeded! New AUC: {score:.4f} (old: {self.best_score:.4f})")
                self.best_score = score
                self.best_params = refined_params.copy()

        self.best_params = {
            'lr': float(self.best_params['lr']),
            'weight_decay': float(self.best_params['weight_decay']),
            'batch_size': int(self.best_params['batch_size']),
            'gcn_hidden_dim': int(self.best_params['gcn_hidden_dim']),
            'cnn_hidden_dim': int(self.best_params['cnn_hidden_dim']),
            'fusion_dim': int(self.best_params['fusion_dim']),
            'num_fuzzy_rules': int(self.best_params['num_fuzzy_rules'])
        }

        print(f"\nHyperparameter optimization completed!")
        print(f"Best validation AUC: {self.best_score:.4f}")
        print(f"Best parameters: {self.best_params}")

        return self.best_params

    def get_optimization_history(self):
        return self.optimization_history


class DTIDataset(torch.utils.data.Dataset):

    def __init__(self, csv_path, graph_data=None, slices=None, chemberta_features=None,
                 esm2_features=None, max_protein_len=1000):
        self.df = pd.read_csv(csv_path)
        self.graph_data = graph_data
        self.slices = slices
        self.chemberta_features = chemberta_features or {}
        self.esm2_features = esm2_features or {}
        self.max_protein_len = max_protein_len

        required_cols = ['SMILES', 'Protein', 'Y']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Dataset must contain column '{col}'")

        print(f"Loaded dataset {csv_path}: {len(self.df)} samples")
        print(f"Positive samples: {self.df['Y'].sum()}, negative samples: {len(self.df) - self.df['Y'].sum()}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        smiles = str(row['SMILES'])
        sequence = str(row['Protein'])
        label = float(row['Y'])

        if self.graph_data is not None and self.slices is not None:
            try:
                data = self.graph_data.__class__()
                if hasattr(self.graph_data, '__num_nodes__'):
                    data.num_nodes = self.graph_data.__num_nodes__[idx]
                for key in self.graph_data.keys():
                    item, slices = self.graph_data[key], self.slices[key]
                    s = list(repeat(slice(None), item.dim()))
                    s[data.__cat_dim__(key, item)] = slice(slices[idx], slices[idx + 1])
                    data[key] = item[tuple(s)]

                if data.x.dim() == 1:
                    data.x = data.x.unsqueeze(-1)
            except Exception as e:
                print(f"Warning: failed to load graph data: {e}")
                data = Data(
                    x=torch.zeros((1, 41), dtype=torch.float),
                    edge_index=torch.zeros((2, 0), dtype=torch.long),
                    edge_attr=torch.zeros((0, 4), dtype=torch.float)
                )
        else:
            data = Data(
                x=torch.zeros((1, 41), dtype=torch.float),
                edge_index=torch.zeros((2, 0), dtype=torch.long),
                edge_attr=torch.zeros((0, 4), dtype=torch.float)
            )

        protein_feats = self.sequence_to_features(sequence)

        chemberta_feat = self.chemberta_features.get(smiles, np.zeros(384))
        if isinstance(chemberta_feat, torch.Tensor):
            chemberta_feat = chemberta_feat.numpy()
        chemberta_feat = chemberta_feat.flatten()[:384]


        esm2_feat = self.esm2_features.get(sequence, np.zeros(1280))
        if isinstance(esm2_feat, torch.Tensor):
            esm2_feat = esm2_feat.numpy()
        esm2_feat = esm2_feat.flatten()[:1280]

        return data, protein_feats, torch.tensor(label, dtype=torch.float), chemberta_feat, esm2_feat

    def sequence_to_features(self, sequence):
        aa_dict = {
            'A': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'R': [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'N': [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'D': [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'C': [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'Q': [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'E': [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'G': [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'H': [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'I': [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'L': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            'K': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            'M': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            'F': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            'P': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            'S': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            'T': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            'W': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            'Y': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            'V': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
        }

        features = []
        for aa in sequence[:self.max_protein_len]:
            features.append(aa_dict.get(aa.upper(), [0] * 20))

        while len(features) < self.max_protein_len:
            features.append([0] * 20)

        features = [f + [0] * 6 for f in features]

        return torch.FloatTensor(features)


def collate_dti_batch(batch):
    drug_graphs, protein_feats, labels, chemberta_feats, esm2_feats = zip(*batch)

    drug_batch = Batch.from_data_list(drug_graphs)
    protein_feats = torch.stack(protein_feats)
    labels = torch.stack(labels)

    chemberta_tensors = []
    for feat in chemberta_feats:
        if isinstance(feat, np.ndarray):
            tensor = torch.from_numpy(feat).float()
        else:
            tensor = torch.tensor(feat).float()

        if tensor.numel() > 384:
            tensor = tensor[:384]
        elif tensor.numel() < 384:
            padding = torch.zeros(384 - tensor.numel())
            tensor = torch.cat([tensor, padding])

        chemberta_tensors.append(tensor)
    chemberta_feats = torch.stack(chemberta_tensors)

    esm2_tensors = []
    for feat in esm2_feats:
        if isinstance(feat, np.ndarray):
            tensor = torch.from_numpy(feat).float()
        else:
            tensor = torch.tensor(feat).float()

        if tensor.numel() > 1280:
            tensor = tensor[:1280]
        elif tensor.numel() < 1280:
            padding = torch.zeros(1280 - tensor.numel())
            tensor = torch.cat([tensor, padding])

        esm2_tensors.append(tensor)
    esm2_feats = torch.stack(esm2_tensors)

    return drug_batch, protein_feats, labels, chemberta_feats, esm2_feats


def evaluate_dti(model, data_loader, device, threshold=0.5):
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            drug_graph, protein_feats, labels, chemberta_feats, esm2_feats = batch

            drug_graph = drug_graph.to(device)
            protein_feats = protein_feats.to(device)
            chemberta_feats = chemberta_feats.to(device)
            esm2_feats = esm2_feats.to(device)

            logits = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
            probs = torch.sigmoid(logits)

            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy().flatten())
            all_preds.extend((probs.cpu().numpy().flatten() >= threshold).astype(int))

    all_labels = np.array(all_labels).flatten()
    all_probs = np.array(all_probs).flatten()
    all_preds = np.array(all_preds).flatten()

    metrics = get_all_metrics(all_labels, all_probs, threshold)

    return metrics, all_probs, all_preds, all_labels


def train_dti_model_with_params(model, train_loader, val_loader, params, num_epochs=200):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv1d):
            nn.init.xavier_uniform_(m.weight)

    model.apply(init_weights)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params['lr'],
        weight_decay=params['weight_decay']
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=20,
        T_mult=2,
        eta_min=1e-6
    )

    train_losses = []
    val_metrics_history = []
    learning_rates = []
    best_val_auc = 0.0

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]')

        for batch in train_bar:
            drug_graph, protein_feats, labels, chemberta_feats, esm2_feats = batch

            drug_graph = drug_graph.to(device)
            protein_feats = protein_feats.to(device)
            chemberta_feats = chemberta_feats.to(device)
            esm2_feats = esm2_feats.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
            loss = criterion(logits, labels.unsqueeze(1))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix({'loss': loss.item()})

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_metrics, _, _, _ = evaluate_dti(model, val_loader, device)
        val_metrics_history.append(val_metrics)

        current_val_auc = val_metrics['AUC']
        current_val_f1 = val_metrics['F1']

        current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)
        scheduler.step()

        print(
            f'Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val AUC: {current_val_auc:.4f}, Val F1: {current_val_f1:.4f}, LR: {current_lr:.2e}')

        if current_val_auc > best_val_auc:
            best_val_auc = current_val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': best_val_auc,
                'val_metrics': val_metrics
            }, 'checkpoints/best_dti_model_optimized.pth')
            print(f'Saved best model, validation AUC: {best_val_auc:.4f}')

        if (epoch + 1) % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_metrics': val_metrics
            }, f'checkpoints/dti_checkpoint_epoch_{epoch + 1}_optimized.pth')

    return model, train_losses, val_metrics_history, learning_rates


def load_features(feature_paths):
    features = {}
    for path in feature_paths:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    loaded_features = pickle.load(f)
                    if isinstance(loaded_features, dict):
                        features.update(loaded_features)
                    else:
                        print(f"Warning: features in {path} are not in dict format")
                print(f"Loaded feature file: {path}, containing {len(loaded_features)} features")
            except Exception as e:
                print(f"Failed to load feature file {path}: {e}")
        else:
            print(f"Feature file does not exist: {path}")
    return features


def load_graph_data(graph_path):
    if os.path.exists(graph_path):
        try:
            graph_data, slices = torch.load(graph_path, weights_only=False)
            print(f"Loaded graph data: {graph_path}")
            return graph_data, slices
        except Exception as e:
            print(f"Failed to load graph data {graph_path}: {e}")
            return None, None
    else:
        print(f"Graph data file does not exist: {graph_path}")
        return None, None


def main():
    print("=" * 80)
    print("DTI binary classification model training (with hyperparameter optimization)")
    print("=" * 80)

    dataset_name = "human"
    data_dir = f"data/{dataset_name}"

    if not os.path.exists(data_dir):
        print(f"Error: data directory '{data_dir}' does not exist!")
        return

    print("\nLoading feature files...")
    chemberta_features = load_features([
        f"{data_dir}/processed/chemberta_features.pkl"
    ])

    esm2_features = load_features([
        f"{data_dir}/processed/esm2_features.pkl"
    ])

    print("\nLoading graph data...")
    train_graph_result = load_graph_data(f"{data_dir}/processed/processed_data_train.pt")
    val_graph_result = load_graph_data(f"{data_dir}/processed/processed_data_valid.pt")
    test_graph_result = load_graph_data(f"{data_dir}/processed/processed_data_test.pt")

    if train_graph_result is not None:
        train_graph_data, train_slices = train_graph_result
    else:
        train_graph_data, train_slices = None, None

    if val_graph_result is not None:
        val_graph_data, val_slices = val_graph_result
    else:
        val_graph_data, val_slices = None, None

    if test_graph_result is not None:
        test_graph_data, test_slices = test_graph_result
    else:
        test_graph_data, test_slices = None, None

    required_csv_files = [
        f"{data_dir}/raw/datatrain.csv",
        f"{data_dir}/raw/datavalid.csv",
        f"{data_dir}/raw/datatest.csv"
    ]

    for csv_file in required_csv_files:
        if not os.path.exists(csv_file):
            print(f"Error: CSV file '{csv_file}' does not exist!")
            return

    print("\nCreating datasets...")
    try:
        train_dataset = DTIDataset(
            csv_path=f"{data_dir}/raw/datatrain.csv",
            graph_data=train_graph_data,
            slices=train_slices,
            chemberta_features=chemberta_features,
            esm2_features=esm2_features
        )

        val_dataset = DTIDataset(
            csv_path=f"{data_dir}/raw/datavalid.csv",
            graph_data=val_graph_data,
            slices=val_slices,
            chemberta_features=chemberta_features,
            esm2_features=esm2_features
        )

        test_dataset = DTIDataset(
            csv_path=f"{data_dir}/raw/datatest.csv",
            graph_data=test_graph_data,
            slices=test_slices,
            chemberta_features=chemberta_features,
            esm2_features=esm2_features
        )
    except Exception as e:
        print(f"Error occurred while creating datasets: {e}")
        return

    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size: {len(test_dataset)}")

    print("\nCreating data loaders...")
    batch_size = 64

    try:
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )

        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )

        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )
    except Exception as e:
        print(f"Error occurred while creating data loaders: {e}")
        return

    fixed_params = {
        'atom_dim': 41,
        'gcn_out_dim': 64,
        'chemberta_dim': 384,
        'protein_dim': 26,
        'cnn_out_dim': 64,
        'esm2_dim': 1280,
    }

    print("\nStarting hyperparameter optimization...")
    optimizer = BayesianHyperparameterOptimizerDTI(
        train_loader=train_loader,
        val_loader=val_loader,
        model_class=SimpleDTAModel,
        fixed_params=fixed_params
    )

    best_params = optimizer.optimize(n_calls=15, random_starts=5)

    history = optimizer.get_optimization_history()
    if history:
        history_df = pd.DataFrame(history)
        history_df.to_csv(f'{dataset_name}_hyperparameter_optimization_history_dti.csv', index=False)
        print(f"Optimization history saved")

    print(f"\nBest parameters: {best_params}")

    print("Creating final model with best parameters...")
    final_model_params = fixed_params.copy()
    final_model_params.update({
        'gcn_hidden_dim': best_params['gcn_hidden_dim'],
        'cnn_hidden_dim': best_params['cnn_hidden_dim'],
        'fusion_dim': best_params['fusion_dim'],
        'num_fuzzy_rules': best_params['num_fuzzy_rules'],
        'num_fuzzy_rules_protein': best_params['num_fuzzy_rules']
    })

    final_model = SimpleDTAModel(**final_model_params)

    try:
        train_loader_final = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=best_params['batch_size'],
            shuffle=True,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )

        val_loader_final = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=best_params['batch_size'],
            shuffle=False,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )

        test_loader_final = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=best_params['batch_size'],
            shuffle=False,
            collate_fn=collate_dti_batch,
            num_workers=0,
            pin_memory=True
        )
    except Exception as e:
        print(f"Error occurred while recreating data loaders: {e}")
        return

    print("Training final model with best parameters...")
    try:
        trained_model, train_losses, val_metrics_history, learning_rates = train_dti_model_with_params(
            final_model,
            train_loader_final,
            val_loader_final,
            best_params,
            num_epochs=100
        )
    except Exception as e:
        print(f"Error occurred while training model: {e}")
        return

    print("\nTesting model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        test_metrics, test_probs, test_preds, test_labels = evaluate_dti(
            trained_model,
            test_loader_final,
            device
        )
    except Exception as e:
        print(f"Error occurred while testing model: {e}")
        return

    print("\n" + "=" * 80)
    print("Test set performance:")
    print("=" * 80)
    print_metrics(test_metrics)
    print("=" * 80)

    print("\nSaving results...")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('results', exist_ok=True)

    test_results_df = pd.DataFrame({
        'true_label': test_labels,
        'predicted_probability': test_probs,
        'predicted_label': test_preds
    })
    test_results_df.to_csv(f'results/dti_test_results_optimized_{timestamp}.csv', index=False)

    history_data = {
        'epoch': list(range(1, len(train_losses) + 1)),
        'train_loss': train_losses,
        'learning_rate': learning_rates[:len(train_losses)],
    }

    for metric_name in val_metrics_history[0].keys():
        history_data[f'val_{metric_name}'] = [metrics[metric_name] for metrics in val_metrics_history]

    history_df = pd.DataFrame(history_data)
    history_df.to_csv(f'results/dti_training_history_optimized_{timestamp}.csv', index=False)

    pd.DataFrame([final_model_params]).to_csv(f'results/dti_model_parameters_optimized_{timestamp}.csv', index=False)
    pd.DataFrame([best_params]).to_csv(f'results/dti_best_hyperparameters_{timestamp}.csv', index=False)

    if history:
        pd.DataFrame(history).to_csv(f'results/dti_hyperparameter_optimization_history_{timestamp}.csv', index=False)

    print(f"\nAll results have been saved to the 'results/' directory")
    print(f"Timestamp: {timestamp}")


if __name__ == "__main__":
    main()