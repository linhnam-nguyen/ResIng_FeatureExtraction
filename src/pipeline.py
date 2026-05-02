import torch
import os
import glob
from src.models.cad_gnn import CADGNN
from src.core.segmentation import RegionGrower
from src.core.symmetry import SymmetryDetector
from src.processing.preprocessor import ABCPreprocessor
from src.core.brep_gen import BRepGraphGenerator
from torch_geometric.data import Batch

class CADFeatureExtractor:
    """
    End-to-end CAD Feature Extraction Pipeline:
    1. Preprocess raw geometry (OBJ/STEP) -> Graph
    2. GNN Inference -> Type, Params, Embeddings
    3. Region Growing -> Instance Segmentation
    4. Symmetry Detection -> Geometric Regularization
    5. B-Rep Graph Construction -> Semantic Feature Recognition
    """
    def __init__(self, model_path="cad_gnn_weights.pth", device=None):
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
            
        self.model = CADGNN(hidden_channels=128, out_channels=9).to(self.device)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded weights from {model_path}")
        else:
            print(f"Warning: Weights not found at {model_path}. Using random initialization.")
        
        self.model.eval()
        self.grower = RegionGrower(self.model)
        self.symmetry = SymmetryDetector()
        self.brep_gen = BRepGraphGenerator()

    def process_file(self, geom_path):
        """
        Full pipeline for a single file.
        """
        # 1. Preprocess
        processor = ABCPreprocessor(".", ".", ".")
        data = processor.process_model("test_model", os.path.dirname(geom_path))
        
        if data is None:
            print("Failed to preprocess geometry.")
            return None

        data = data.to(self.device)
        
        # 2. Inference
        with torch.no_grad():
            node_logits, param_preds, latent_embeds, _ = self.model(data.x, data.edge_index, data.batch)
            node_preds = node_logits.argmax(dim=1)
            
        # 3. Region Growing (Segmentation)
        inst_labels = self.grower.segment(latent_embeds, data.edge_index)
        
        # 4. Symmetry Regularization
        reg_params = self.symmetry.regularize(node_preds.cpu(), param_preds.cpu())
        
        # 5. Compile Results
        results = []
        unique_instances = torch.unique(inst_labels)
        for inst_id in unique_instances:
            if inst_id == -1: continue
            
            mask = (inst_labels == inst_id)
            # Majority vote for type
            types = node_preds[mask]
            final_type = torch.mode(types).values.item()
            
            # Average parameters for the instance
            final_params = reg_params[mask].mean(dim=0).tolist()
            
            results.append({
                'instance_id': inst_id.item(),
                'type': final_type,
                'type_name': list(ABCPreprocessor.TYPE_MAP.keys())[final_type],
                'parameters': final_params,
                'num_faces': mask.sum().item(),
                'face_indices': mask.nonzero(as_tuple=True)[0].cpu().tolist()
            })
            
        # 6. Phase 5: B-Rep Graph and Semantic Features
        primitive_graph = self._build_primitive_graph(results, data.edge_index)
        semantic_features = self.brep_gen.extract_semantic_features(primitive_graph)
        
        return {
            'instances': results,
            'semantic_features': semantic_features,
            'primitive_graph': primitive_graph
        }

    def _build_primitive_graph(self, instances, face_edge_index):
        import networkx as nx
        G = nx.Graph()
        
        # Map face index to instance ID
        face_to_inst = {}
        for inst in instances:
            G.add_node(inst['instance_id'], **inst)
            for face_idx in inst['face_indices']:
                face_to_inst[face_idx] = inst['instance_id']
                
        # Connect instances if their faces are adjacent
        u_faces, v_faces = face_edge_index[0].cpu().tolist(), face_edge_index[1].cpu().tolist()
        for u_f, v_f in zip(u_faces, v_faces):
            u_inst = face_to_inst.get(u_f)
            v_inst = face_to_inst.get(v_f)
            if u_inst is not None and v_inst is not None and u_inst != v_inst:
                G.add_edge(u_inst, v_inst)
                
        return G

if __name__ == "__main__":
    # Test on one of the glb/obj files if available
    extractor = CADFeatureExtractor()
    test_files = glob.glob("test*.glb") + glob.glob("test*.obj")
    if test_files:
        print(f"Testing on {test_files[0]}...")
        features = extractor.process_file(test_files[0])
        if features:
            for feat in features:
                print(f"Detected {feat['type_name']} (Instance {feat['instance_id']}) with {feat['num_faces']} faces.")
                print(f"  Params: {feat['parameters'][:7]}") # Print first 7 params (loc, z_axis, radius)
