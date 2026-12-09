from itertools import repeat
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from metrics import *
from rdkit import Chem
from torch_geometric.data import Data, Batch
from sklearn.metrics import mean_squared_error
import math
import random
from model import SimpleDTAModel
from tqdm import tqdm
import pickle
import warnings

warnings.filterwarnings('ignore')

from bayesian_optimizer import BayesianHyperparameterOptimizer


def load_dataset(dataset_name, split='train'):
    if split == 'train':
        file_path = 'datatrain.csv'
        graph_file = 'processed_data_train.pt'
    elif split == 'val':
        file_path = 'datavalid.csv'
        graph_file = 'processed_data_valid.pt'
    elif split == 'test':
        file_path = 'datatest.csv'
        graph_file = 'processed_data_test.pt'
    else:
        raise ValueError("Invalid split type. Use 'train', 'val', or 'test'")

    csv_path = f'data/{dataset_name}/raw/{file_path}'
    df = pd.read_csv(csv_path)


    graph_path = f'data/{dataset_name}/processed/{graph_file}'
    graph_data, slices = torch.load(graph_path, weights_only=False)


    affinity_pairs = []
    for idx, row in df.iterrows():
        smi = row['compound_iso_smiles']
        sequence = row['target_sequence']
        affinity = row['affinity']
        affinity_pairs.append((idx, smi, sequence, affinity))

    return affinity_pairs, graph_data, slices


def sequence_to_features(sequence, max_length=1000):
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
    for aa in sequence[:max_length]:
        features.append(aa_dict.get(aa, [0] * 20))

    while len(features) < max_length:
        features.append([0] * 20)

    features = [f + [0] * 6 for f in features]

    return torch.FloatTensor(features)


class DTADataset(torch.utils.data.Dataset):
    def __init__(self, affinity_pairs, graph_data, slices, chemberta_features, esm2_features):
        self.chemberta_features = chemberta_features
        self.esm2_features = esm2_features
        self.affinity_pairs = affinity_pairs
        self.graph_data = graph_data
        self.slices = slices

    def __len__(self):
        return len(self.affinity_pairs)

    def __getitem__(self, idx):
        orig_idx, drug_smi, target_seq, affinity = self.affinity_pairs[idx]

        chemberta_feat = self.chemberta_features.get(drug_smi, np.zeros(384))
        if isinstance(chemberta_feat, torch.Tensor):
            chemberta_feat = chemberta_feat.numpy()

        chemberta_feat = chemberta_feat.flatten()

        esm2_feat = self.esm2_features.get(target_seq, np.zeros(1280))
        if isinstance(esm2_feat, torch.Tensor):
            esm2_feat = esm2_feat.numpy()

        esm2_feat = esm2_feat.flatten()
        if esm2_feat.size > 1280:
            esm2_feat = esm2_feat[:1280]
        elif esm2_feat.size < 1280:
            esm2_feat = np.pad(esm2_feat, (0, 1280 - esm2_feat.size))

        data = self.graph_data.__class__()
        if hasattr(self.graph_data, '__num_nodes__'):
            data.num_nodes = self.graph_data.__num_nodes__[orig_idx]
        for key in self.graph_data.keys():
            item, slices = self.graph_data[key], self.slices[key]
            s = list(repeat(slice(None), item.dim()))
            s[data.__cat_dim__(key, item)] = slice(slices[orig_idx], slices[orig_idx + 1])
            data[key] = item[tuple(s)]

        if data.x.dim() == 1:
            data.x = data.x.unsqueeze(-1)

        protein_feats = sequence_to_features(target_seq)

        return data, protein_feats, torch.tensor(affinity, dtype=torch.float), chemberta_feat, esm2_feat


def collate_fn(batch):
    drug_graphs, protein_feats, affinities, chemberta_feats, esm2_feats = zip(*batch)

    drug_batch = Batch.from_data_list(drug_graphs)
    protein_feats = torch.stack(protein_feats)
    affinities = torch.stack(affinities)

    chemberta_tensors = []
    for feat in chemberta_feats:
        if isinstance(feat, np.ndarray):
            chemberta_tensors.append(torch.from_numpy(feat).float())
        else:
            chemberta_tensors.append(torch.tensor(feat).float())

    chemberta_feats = torch.stack(chemberta_tensors)

    esm2_tensors = []
    for feat in esm2_feats:
        if isinstance(feat, np.ndarray):
            tensor_feat = torch.from_numpy(feat).float()
        else:
            tensor_feat = torch.tensor(feat).float()

        if tensor_feat.dim() > 1:
            tensor_feat = tensor_feat.mean(dim=0)

        if tensor_feat.numel() > 1280:
            tensor_feat = tensor_feat[:1280]
        elif tensor_feat.numel() < 1280:
            padding = torch.zeros(1280 - tensor_feat.numel())
            tensor_feat = torch.cat([tensor_feat, padding])

        esm2_tensors.append(tensor_feat)

    esm2_feats = torch.stack(esm2_tensors)

    return drug_batch, protein_feats, affinities, chemberta_feats, esm2_feats


def evaluate_model(model, data_loader):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    predictions = []
    true_values = []

    with torch.no_grad():
        eval_bar = tqdm(data_loader, desc='Evaluating')
        for batch in data_loader:
            drug_graph, protein_feats, affinity, chemberta_feats, esm2_feats = batch

            drug_graph = drug_graph.to(device)
            protein_feats = protein_feats.to(device)
            chemberta_feats = chemberta_feats.to(device)
            esm2_feats = esm2_feats.to(device)

            pred = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
            predictions.extend(pred.cpu().numpy())
            true_values.extend(affinity.numpy())

    predictions = np.array(predictions).flatten()
    true_values = np.array(true_values).flatten()

    mse = get_mse(true_values, predictions)
    rmse = get_rmse(true_values, predictions)
    ci = get_cindex(true_values, predictions)
    rm2 = get_rm2(true_values, predictions)

    return mse, rmse, ci, rm2, predictions, true_values


def train_model_with_params(model, train_loader, val_loader, params, num_epochs=800, patience=60):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params['lr'],
        weight_decay=params['weight_decay']
    )

    criterion = nn.MSELoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=20,
        T_mult=2,
        eta_min=1e-6
    )

    best_val_loss = float('inf')
    best_model_state = None
    early_stop_counter = 0

    train_losses = []
    val_losses = []
    learning_rates = []

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]')

        for batch in train_bar:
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

            train_loss += loss.item()
            train_bar.set_postfix({'loss': loss.item()})

        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        val_bar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Val]')
        with torch.no_grad():
            for batch in val_bar:
                drug_graph, protein_feats, affinity, chemberta_feats, esm2_feats = batch

                drug_graph = drug_graph.to(device)
                protein_feats = protein_feats.to(device)
                chemberta_feats = chemberta_feats.to(device)
                esm2_feats = esm2_feats.to(device)
                affinity = affinity.to(device)

                pred = model(drug_graph, protein_feats, chemberta_feats, esm2_feats)
                loss = criterion(pred, affinity)
                val_loss += loss.item()
                val_bar.set_postfix({'loss': loss.item()})

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        learning_rates.append(current_lr)

        print(
            f'Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.2e}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            best_model_state = model.state_dict().copy()
            torch.save(best_model_state, 'best_model_optimized.pth')
            print(f'✅ Best model saved, validation loss: {best_val_loss:.4f}')
        else:
            early_stop_counter += 1
            print(f'⚠️  Validation loss did not improve ({early_stop_counter}/{patience})')

            if early_stop_counter >= patience:
                print(f'🛑 Validation loss did not improve for {patience} consecutive epochs, stopping training early!')
                break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f'Loaded best model (validation loss: {best_val_loss:.4f})')
    else:
        print('Best model not found, using the last saved model')

    return model, train_losses, val_losses, learning_rates


def main():
    dataset_name = "davis"

    chemberta_path = 'data/davis/processed/chemberta_features.pkl'
    try:
        with open(chemberta_path, 'rb') as f:
            chemberta_features = pickle.load(f)
            print(f" ChemBERTa features loaded successfully, total {len(chemberta_features)} samples")
    except Exception as e:
        print(f"ChemBERTa loading failed: {e}")
        chemberta_features = {}

    esm2_path = 'data/davis/processed/esm2_features.pkl'
    try:
        with open(esm2_path, 'rb') as f:
            esm2_features = pickle.load(f)
            print(f"ESM2 features loaded successfully, total {len(esm2_features)} samples")
    except Exception as e:
        print(f" ESM2 loading failed: {e}")
        esm2_features = {}

    print("Loading training data...")
    train_pairs, train_graph_data, train_slices = load_dataset(dataset_name, 'train')
    print("Loading validation data...")
    val_pairs, val_graph_data, val_slices = load_dataset(dataset_name, 'val')
    print("Loading test data...")
    test_pairs, test_graph_data, test_slices = load_dataset(dataset_name, 'test')

    print("Creating datasets...")
    train_dataset = DTADataset(train_pairs, train_graph_data, train_slices, chemberta_features, esm2_features)
    val_dataset = DTADataset(val_pairs, val_graph_data, val_slices, chemberta_features, esm2_features)
    test_dataset = DTADataset(test_pairs, test_graph_data, test_slices, chemberta_features, esm2_features)

    print("Creating data loaders...")
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    fixed_params = {
        'atom_dim': 22,
        'gcn_out_dim': 64,
        'chemberta_dim': 384,
        'protein_dim': 26,
        'cnn_out_dim': 64,
        'esm2_dim': 1280,
        'esm2_proj_dim': 64
    }

    print("Starting Bayesian hyperparameter optimization...")
    optimizer = BayesianHyperparameterOptimizer(
        train_loader=train_loader,
        val_loader=val_loader,
        model_class=SimpleDTAModel,
        fixed_params=fixed_params
    )

    best_params = optimizer.optimize(n_calls=15, random_starts=5)

    history = optimizer.get_optimization_history()
    history_df = pd.DataFrame(history)
    history_df.to_csv(f'{dataset_name}_bayesian_optimization_history.csv', index=False)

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

    train_loader_final = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=best_params['batch_size'],
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader_final = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=best_params['batch_size'],
        shuffle=False,
        collate_fn=collate_fn
    )

    print("Training final model with best parameters...")
    trained_model, train_losses, val_losses, learning_rates = train_model_with_params(
        final_model,
        train_loader_final,
        val_loader_final,
        best_params,
        num_epochs=800
    )

    print("Testing model...")
    mse, rmse, ci, rm2, predictions, true_values = evaluate_model(trained_model, test_loader)
    print(f"Test set performance: MSE={mse:.4f}, RMSE={rmse:.4f}, CI={ci:.4f}, RM2={rm2:.4f}")

    print("Saving results...")
    results_df = pd.DataFrame({
        'true_affinity': true_values,
        'predicted_affinity': predictions
    })
    results_df.to_csv(f'{dataset_name}_optimized_results.csv', index=False)

    history_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'learning_rate': learning_rates
    })
    history_df.to_csv(f'{dataset_name}_optimized_training_history.csv', index=False)

    params_df = pd.DataFrame([best_params])
    params_df.to_csv(f'{dataset_name}_best_target_parameters.csv', index=False)


if __name__ == "__main__":
    main()