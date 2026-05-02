import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
import numpy as np
import os
from src.models.cad_gnn import CADGNN
from src.core.segmentation import RegionGrower
from scripts.train import ABCDDataset

def calculate_miou(pred_inst, target_inst):
    """
    PrimitiveNet Mean IoU for instance segmentation.
    Matches each predicted instance with the target instance that has max overlap.
    """
    unique_preds = torch.unique(pred_inst)
    unique_preds = unique_preds[unique_preds != -1]
    
    unique_targets = torch.unique(target_inst)
    unique_targets = unique_targets[unique_targets != -1]
    
    if len(unique_targets) == 0: return 1.0 if len(unique_preds) == 0 else 0.0
    if len(unique_preds) == 0: return 0.0

    ious = []
    # For each target instance, find the max IoU with any predicted instance
    for t_id in unique_targets:
        target_mask = (target_inst == t_id)
        max_iou = 0
        for p_id in unique_preds:
            pred_mask = (pred_inst == p_id)
            # Ensure same device
            if pred_mask.device != target_mask.device:
                pred_mask = pred_mask.to(target_mask.device)
            intersection = (target_mask & pred_mask).sum().item()
            union = (target_mask | pred_mask).sum().item()
            iou = intersection / union if union > 0 else 0
            max_iou = max(max_iou, iou)
        ious.append(max_iou)
    
    return np.mean(ious)

def evaluate():
    # NVIDIA GPU detection
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    dataset = ABCDDataset("data/processed_graphs")
    if len(dataset) == 0:
        print("No processed data found for evaluation.")
        return

    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = CADGNN(hidden_channels=128, out_channels=9).to(device)
    if os.path.exists("cad_gnn_weights.pth"):
        model.load_state_dict(torch.load("cad_gnn_weights.pth", map_location=device))
        print("Loaded weights from cad_gnn_weights.pth")
    
    model.eval()
    grower = RegionGrower(model)
    
    all_acc = []
    all_miou = []

    print(f"Evaluating {len(dataset)} models...")
    with torch.no_grad():
        for i, data in enumerate(loader):
            data = data.to(device)
            node_logits, _, latent_embeds, _ = model(data.x, data.edge_index, data.batch)
            
            # 1. Semantic Accuracy
            if hasattr(data, 'y') and data.y is not None:
                preds = node_logits.argmax(dim=1)
                acc = (preds == data.y).float().mean().item()
                all_acc.append(acc)
                
            # 2. Instance mIoU (PrimitiveNet Benchmark)
            if hasattr(data, 'inst') and data.inst is not None:
                pred_inst = grower.segment(latent_embeds, data.edge_index)
                miou = calculate_miou(pred_inst, data.inst)
                all_miou.append(miou)

    if all_acc:
        print(f"Benchmark Results:")
        print(f"Mean Semantic Accuracy: {np.mean(all_acc):.4f}")
        if all_miou:
            print(f"Mean Instance mIoU:    {np.mean(all_miou):.4f}")
    else:
        print("No labels found for evaluation.")

if __name__ == "__main__":
    evaluate()
