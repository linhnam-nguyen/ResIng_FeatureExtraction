import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import dropout_edge
import os
import glob
from src.models.cad_gnn import CADGNN
from torch.nn import CrossEntropyLoss, MSELoss, BCELoss
from torch.optim import Adam
import copy

class ABCDDataset(torch.utils.data.Dataset):
    def __init__(self, processed_dir):
        self.processed_dir = processed_dir
        self.files = glob.glob(os.path.join(processed_dir, "*.pt"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return torch.load(self.files[idx], weights_only=False)

def augment_graph(data):
    """
    Apply Edge Perturbation for Contrastive Learning (CADGCL).
    Randomly drops 10% of edges to create a different 'view' of the same model.
    """
    aug_data = copy.copy(data)
    if aug_data.edge_index.numel() > 0:
        new_edge_index, _ = dropout_edge(aug_data.edge_index, p=0.1)
        aug_data.edge_index = new_edge_index
    return aug_data

def train(epochs=100, batch_size=8, save_path="cad_gnn_weights.pth"):
    if torch.cuda.is_available():
        device = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device('cpu')

    dataset = ABCDDataset("data/processed_graphs")
    if len(dataset) < 5:
        print("Error: Not enough data for training.")
        return
            
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = CADGNN(hidden_channels=128, out_channels=9).to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    cls_criterion = CrossEntropyLoss()
    reg_criterion = MSELoss(reduction='sum')
    disc_criterion = BCELoss()

    best_val_loss = float('inf')

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        total_contrastive = 0
        
        for data in train_loader:
            if data.x.shape[0] == 0: continue
            data = data.to(device)
            
            # 1. Standard Forward Pass
            optimizer.zero_grad()
            node_logits, param_preds, latent_embeds, graph_embed1 = model(data.x, data.edge_index, data.batch)
            
            loss = 0
            # Supervised Losses
            if hasattr(data, 'y') and data.y is not None:
                loss += cls_criterion(node_logits, data.y)
            if hasattr(data, 'params') and data.params is not None:
                valid_mask = (data.y != 8)
                if valid_mask.sum() > 0:
                    loss += 0.5 * reg_criterion(param_preds[valid_mask], data.params[valid_mask]) / max(1, valid_mask.sum().item())
            if hasattr(data, 'inst') and data.inst is not None and data.edge_index.size(1) > 0:
                u, v = data.edge_index[0], data.edge_index[1]
                same_inst = (data.inst[u] == data.inst[v]) & (data.inst[u] != -1) & (data.inst[v] != -1)
                disc_pred = model.discriminate(latent_embeds[u], latent_embeds[v])
                loss += disc_criterion(disc_pred, same_inst.float())
            
            # 2. Unsupervised Contrastive Loss (CADGCL)
            # Create second view via augmentation
            aug_data = augment_graph(data)
            _, _, _, graph_embed2 = model(aug_data.x, aug_data.edge_index, aug_data.batch)
            
            cl_loss = model.contrastive_loss(graph_embed1, graph_embed2)
            loss += 0.1 * cl_loss # Weight for unsupervised term
            total_contrastive += cl_loss.item()
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data in val_loader:
                if data.x.shape[0] == 0: continue
                data = data.to(device)
                node_logits, _, _, _ = model(data.x, data.edge_index, data.batch)
                if hasattr(data, 'y') and data.y is not None:
                    val_loss += cls_criterion(node_logits, data.y).item()

        print(f"Epoch {epoch}/{epochs}, Loss: {total_loss/len(train_loader):.4f} [Contrastive: {total_contrastive/len(train_loader):.4f}], Val: {val_loss/max(1, len(val_loader)):.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

    print("Training complete.")

if __name__ == "__main__":
    train()
