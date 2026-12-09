import torch
from transformers import AutoModel, AutoTokenizer
import pandas as pd
import pickle
from tqdm import tqdm
import os
from huggingface_hub import snapshot_download


def print_gpu_usage():
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    allocated = torch.cuda.memory_allocated(0) / 1024 ** 3
    cached = torch.cuda.memory_reserved(0) / 1024 ** 3
    print(f"GPU memory: total {total:.2f}GB | allocated {allocated:.2f}GB | cached {cached:.2f}GB")


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

model_repo = "seyonec/ChemBERTa-77M-MLM"
local_dir = "/mnt/sunxh/chz2/ChemBERTa-77M-MLM"

if not os.path.exists(local_dir):
    print(f"Downloading model to: {local_dir}")
    snapshot_download(
        repo_id=model_repo,
        local_dir=local_dir,
        local_dir_use_symlinks=False
    )
else:
    print(f"Using local model: {local_dir}")

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
encoder = AutoModel.from_pretrained(local_dir, local_files_only=True).to(device)
encoder.eval()

# Validate model dimensions
print(f"Model hidden size: {encoder.config.hidden_size}")
print(f"Model parameter count: {encoder.num_parameters():,}")

# Read dataset
print("Reading dataset...")
df = pd.read_csv('../data/human_drug_unique.csv')
print(f"Dataset size: {len(df)}")

chemberta_features = {}
print("Starting feature extraction...")

for smile_str in tqdm(df['SMILES'], desc="Extracting features"):
    try:
        inputs = tokenizer(
            smile_str,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = encoder(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]  # (batch_size, 768)
            chemberta_features[smile_str] = embeddings.cpu().numpy().squeeze()

        if len(chemberta_features) % 10 == 0:
            print(f"Processed {len(chemberta_features)}/{len(df)} SMILES")
            print(f"Current SMILES: {smile_str}")
            print(f"Feature shape: {chemberta_features[smile_str].shape}")
            print_gpu_usage()

    except Exception as e:
        print(f"Error processing SMILES '{smile_str}': {str(e)}")
        continue

print(f"Feature extraction complete! Extracted features for {len(chemberta_features)} molecules")

# Validate feature dimensions
if chemberta_features:
    sample_key = list(chemberta_features.keys())[0]
    print(f"Sample feature shape: {chemberta_features[sample_key].shape}")

# Save features
output_path = '../data/human/processed/chemberta_features.pkl'
print(f"Saving features to: {output_path}")
with open(output_path, 'wb') as f:
    pickle.dump(chemberta_features, f)

print("Done!")