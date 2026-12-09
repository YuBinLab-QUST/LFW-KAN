import pickle
import torch
import esm
from torch import autocast
import pandas as pd
from tqdm import tqdm

def print_gpu_usage():
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    cached = torch.cuda.memory_reserved(0) / 1024**3
    print(f"GPU memory: total {total:.2f}GB | allocated {allocated:.2f}GB | cached {cached:.2f}GB")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
model = model.to(device)
model.eval()
batch_converter = alphabet.get_batch_converter(truncation_seq_length=1024)
print("Model loaded")
print_gpu_usage()

data_path = '/mnt/sunxh/chz2/data/davis_protein_unique.csv'
df = pd.read_csv(data_path)
print(f"Data loaded, {len(df)} sequences in total")

esm2_features = {}

for protein_seq in tqdm(df['target_sequence'], desc="Extracting features"):
    data = [("target_sequence", protein_seq)]
    _, _, batch_tokens = batch_converter(data)
    batch_tokens = batch_tokens.to(device)

    with torch.no_grad(), autocast(device_type='cuda'):
        results = model(batch_tokens, repr_layers=[33])
        embedding = results["representations"][33][0].cpu()

    esm2_features[protein_seq] = embedding.numpy()

    del batch_tokens, results, embedding
    torch.cuda.empty_cache()

    print(f"Processed {len(esm2_features)}/{len(df)} proteins")
    print_gpu_usage()
    # Save the processed tokens

with open('../data/davis/processed/esm2_features.pkl', 'wb') as f:
    pickle.dump(esm2_features, f)