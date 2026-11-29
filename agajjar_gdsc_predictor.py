import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import xgboost as xgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from rdkit import Chem
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool


class MolecularEmbeddingGNN(torch.nn.Module):
    def __init__(self, num_node_features=3, embedding_dim=128):
        super(MolecularEmbeddingGNN, self).__init__()

        self.conv1 = GCNConv(num_node_features, 32)
        self.conv2 = GCNConv(32, 64)
        self.conv3 = GCNConv(64, embedding_dim)
        self.regression_head = nn.Linear(embedding_dim, 1)

    def forward(self, data, return_embedding=False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))

        embeddings = global_mean_pool(x, batch)
        if return_embedding:
            return embeddings
        return self.regression_head(embeddings)


def smile_to_graph_object(smiles_string, target_y=None):
    mol = Chem.MolFromSmiles(smiles_string)
    if mol is None:
        return None

    node_features = []
    for atom in mol.GetAtoms():
        atom_feats = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            1.0 if atom.GetIsAromatic() else 0.0
        ]
        node_features.append(atom_feats)

    x = torch.tensor(node_features, dtype=torch.float)

    edge_indices = []
    for bond in mol.GetBonds():
        start_idx = bond.GetBeginAtomIdx()
        end_idx = bond.GetEndAtomIdx()
        edge_indices.append([start_idx, end_idx])
        edge_indices.append([end_idx, start_idx])

    edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    graph_data = Data(x=x, edge_index=edge_index)

    if target_y is not None:
        graph_data.y = torch.tensor([target_y], dtype=torch.float)

    return graph_data


class AgajjarGDSCPredictor:
    def __init__(self, model_dir="."):
        print("Initializing 128D Multimodal GDSC Predictor...", flush=True)

        print("   [Checkpoint 1] Loading cell_universe.pkl...", flush=True)
        self.cell_universe = pd.read_pickle(f"{model_dir}/cell_universe.pkl")

        print("   [Checkpoint 2] Loading target_encoder.joblib...", flush=True)
        self.target_encoder = joblib.load(f"{model_dir}/target_encoder.joblib")

        print("   [Checkpoint 3] Loading xgb_regressor.json...", flush=True)
        self.xgb_model = xgb.XGBRegressor()
        self.xgb_model.load_model(f"{model_dir}/xgb_regressor.json")

        print("   [Checkpoint 4] Initializing GNN Architecture...", flush=True)
        self.gnn = MolecularEmbeddingGNN(num_node_features=3, embedding_dim=128)

        print("   [Checkpoint 5] Loading gnn_model_weights.pt...", flush=True)
        self.gnn.load_state_dict(torch.load(f"{model_dir}/gnn_model_weights.pt", map_location=torch.device('cpu')))
        self.gnn.eval()

        print("   [Checkpoint 6] Setting up feature constraints...", flush=True)
        self.categorical_cols = list(self.target_encoder.cols)
        self.gnn_cols = [f"GNN_feat_{i}" for i in range(128)]
        self.cell_cols = [col for col in self.cell_universe.columns if col.startswith('Cell_feat_')]
        self.expected_features = self.xgb_model.get_booster().feature_names

        print("   SUCCESS: All core assets successfully mapped to memory!", flush=True)

    def predict_molecule(self, smiles_string):
        try:
            graph = smile_to_graph_object(smiles_string)
            if graph is None:
                print(f"RDKit parsing failed for SMILES: {smiles_string}", flush=True)
                return None, None

            if graph.edge_index.numel() == 0 or graph.edge_index.dim() < 2:
                graph.edge_index = torch.empty((2, 0), dtype=torch.long)
            graph.batch = torch.zeros(graph.x.shape[0], dtype=torch.long)

            with torch.no_grad():
                embedding = self.gnn(graph, return_embedding=True)
                gnn_vector = embedding.squeeze(0).cpu().numpy()

            batch_cats = pd.DataFrame({
                'Cancer Type\n(matching TCGA label)': self.cell_universe['Cancer Type\n(matching TCGA label)'],
                'Microsatellite \ninstability Status (MSI)': self.cell_universe['Microsatellite \ninstability Status (MSI)'],
                'Screen Medium': self.cell_universe['Screen Medium'],
                'Growth Properties': self.cell_universe['Growth Properties'],
                'TARGET': ['UNKNOWN'] * len(self.cell_universe),
                'TARGET_PATHWAY': ['UNKNOWN'] * len(self.cell_universe)
            })[self.categorical_cols]

            encoded_cats = self.target_encoder.transform(batch_cats).reset_index(drop=True)

            gnn_matrix = np.tile(gnn_vector, (len(self.cell_universe), 1))
            gnn_df = pd.DataFrame(gnn_matrix, columns=self.gnn_cols).reset_index(drop=True)

            cell_df = self.cell_universe[self.cell_cols].reset_index(drop=True)

            final_batch = pd.concat([encoded_cats, gnn_df, cell_df], axis=1)[self.expected_features]
            predictions = self.xgb_model.predict(final_batch)

            return float(np.mean(predictions)), float(np.std(predictions))

        except Exception as e:
            print(f"Critical runtime error processing SMILES {smiles_string}: {e}", flush=True)
            return None, None
