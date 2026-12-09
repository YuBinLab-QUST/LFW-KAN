# LFW-KAN

This is the official PyTorch implementation for the paper: **"A Hybrid Framework Integrating Large Language Models, Fuzzy Logic, and Wavelet Kolmogorov-Arnold Networks for Interpretable Drug-Target Binding Prediction"**.

## Introduction

**LFW-KAN** is an interpretable deep learning framework designed for both Drug-Target Affinity (DTA) regression and Drug-Target Interaction (DTI) classification. To address the challenges of inherent data uncertainty and complex nonlinear interaction mechanisms, this framework integrates large language models (ChemBERTa and ESM-2), fuzzy logic, and a Wavelet Kolmogorov-Arnold Network (WK-MRP).

## Datasets

We evaluate our model on four public benchmark datasets:

* **DTA Regression Tasks**: Davis, KIBA

* **DTI Classification Tasks**: *Human*, *C. elegans*

### 1. Download Sources
*   **DTA (Davis & KIBA)**: Download the standard raw data from the [DeepDTA repository data folder](https://github.com/hkmztrk/DeepDTA/tree/master/data).
*   **DTI (*Human* & *C. elegans*)**: Download the original `data.txt` files from the [CPI_prediction repository dataset folder](https://github.com/masashitsubaki/CPI_prediction/tree/master/dataset). 

### 2. Data Formatting (CSV)
After downloading the raw files, you need to convert them into `.csv` format and place them in the `./data` directory. 

**For DTA (Davis / KIBA):**
The raw DeepDTA format contains separate `ligands_can.txt` (drugs), `proteins.txt` (targets), and a `Y` matrix (affinity matrix where rows correspond to drugs and columns correspond to targets). You need to unpack the `Y` matrix and align the indices to generate the following CSV format:

```text
compound_iso_smiles,target_sequence,affinity
CC(=O)OC1=...,MSPLNQ...,5.2
```

*(Note: `Affinity` refers to Kd for Davis and KIBA score for KIBA. If you are using pKd, ensure the conversion `pKd = -log10(Kd / 1e9)` is applied before training).*

**For DTI (*Human* / *C. elegans*):**

The original files (`data.txt`) are space or tab-separated with three columns: `[SMILES] [Protein Sequence] [Label]`. You can parse them using standard `pandas.read_csv('data.txt', sep='\s+', header=None)` and save them as CSV with the following headers:

```
SMILES,Protein,Y
CC(=O)OC1=...,MSPLNQ...,1
```

*(Note: `Label` is `1` for positive interactions and `0` for negative interactions).*

## Requirements  

```text
torch>=2.0.0
torch-geometric>=2.4.0
torch-scatter>=2.1.0
transformers>=4.30.0
rdkit>=2022.3.1
biopython>=1.80
numpy>=1.24.0
pandas>=1.5.0
scipy>=1.10.0
scikit-learn>=1.2.0
scikit-optimize>=0.9.0
hydra-core>=1.3.0
omegaconf>=2.3.0
einops>=0.6.0
tqdm>=4.65.0
fair-esm>=2.0.0
```

## Usage

### 1. Data Preprocessing

The data preprocessing scripts are located in the `preprocessing/` directory. It contains two main steps: extracting pre-trained language model features (ChemBERTa & ESM-2) and constructing PyG molecular graphs. 

#### 1.1: Extract Pre-trained Features
*(Note: This step requires a GPU with sufficient VRAM, especially for ESM-2).*

```bash
# Extract ChemBERTa features for drugs
python drug_representation_preprocessing.py

# Extract ESM-2 features for proteins
python protein_representation_preprocessing.py
```

#### 1.2: Construct Molecular Graphs

We provide separate scripts for DTA and DTI tasks to handle different atom feature sets.

```
# For DTA tasks (Davis & KIBA)
python drug_graph_construct_dta.py

# For DTI tasks (Human & C. elegans)
python drug_graph_construct_dti.py
```

### 2. Training and Evaluation

We provide separate training scripts for DTA regression and DTI classification tasks. Both scripts include an integrated hyperparameter optimization process before the final training. 

#### 2.1 DTA Regression Task
```bash
python train_dta.py
```

#### 2.2 DTI Classification Task

```
python train_dti.py
```

## Citation

Please cite our paper if you find our work useful in your own research.
