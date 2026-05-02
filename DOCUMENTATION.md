# CAD Feature Extraction & Reconstruction System

This project implements an advanced pipeline for recognizing, segmenting, and mathematically fitting CAD features from raw mesh data (OBJ/STEP). It is built on a rotation-invariant Graph Neural Network (GNN) and incorporates research-backed algorithms for instance segmentation and symmetry regularization.

---

## 1. System Architecture

The pipeline operates in five distinct phases:

1.  **Mesh Preprocessing**: Simplifies complex CAD meshes and clusters coplanar triangles into "Super-Faces" to form a B-Rep Adjacency Graph.
2.  **Rotation-Invariant Encoding**: Uses a GNN backbone (MeshNet-inspired) that encodes relative spatial descriptors, ensuring consistent results regardless of the part's orientation.
3.  **Primitive Classification & Fitting**: A multi-head network predicts:
    *   **Surface Type**: Plane, Cylinder, Cone, Sphere, etc.
    *   **Geometric Parameters**: 10-dim vector (Position, Axis, Radius).
    *   **Latent Embeddings**: High-dimensional features used for boundary detection.
4.  **Adversarial Instance Segmentation**: A Discriminator network evaluates adjacent faces and uses **Region Growing** to group them into discrete CAD instances.
5.  **Topological B-Rep Generation**: Constructs a primitive-level graph where nodes are CAD features and edges are physical intersections, enabling high-level **Semantic Feature Recognition** (e.g., detecting a "Countersunk Hole").

---

## 2. Directory Structure

```text
├── config/                 # YAML files for tolerances and hyperparameters
├── src/                    # Core source code
│   ├── models/             # PyTorch GNN architectures
│   ├── core/               # Geometric algorithms (Segmentation, Symmetry, B-Rep)
│   ├── processing/         # Mesh-to-Graph conversion utilities
│   └── pipeline.py         # The unified CADFeatureExtractor orchestrator
├── scripts/                # Entry points for execution
├── tests/                  # Unit and Integration test suite
└── data/                   # Dataset directory (ABC Dataset chunks)
```

---

## 3. How to Use

### **A. Data Preparation**
To convert raw ABC Dataset models into processed graphs:
```powershell
# Updates and processes models into data/processed_graphs/
$env:PYTHONPATH = "."; python src/processing/preprocessor.py
```

### **B. Training the Model**
To train the multi-head GNN on your processed graphs:
```powershell
# Trains classification, regression, and discriminator heads
$env:PYTHONPATH = "."; python scripts/train.py
```

### **C. Running Inference**
To extract CAD features from a single new file:
```python
from src.pipeline import CADFeatureExtractor

# Initialize the pipeline
extractor = CADFeatureExtractor(model_path="cad_gnn_weights.pth")

# Process a file (OBJ, GLB, or STEP)
results = extractor.process_file("path/to/my_part.obj")

# Access the instances
for inst in results['instances']:
    print(f"Found {inst['type_name']} with radius {inst['parameters'][6]}")

# Access semantic features (like Countersunk Holes)
for sf in results['semantic_features']:
    print(f"Detected {sf['type']} composed of instances {sf['components']}")
```

### **D. Running Tests**
To verify the mathematical integrity of the system:
```powershell
$env:PYTHONPATH = "."; python tests/unit/test_symmetry.py
$env:PYTHONPATH = "."; python tests/integration/test_pipeline.py
```

---

## 4. Configuration & Tuning

Tolerances and model settings are managed in `config/default.yaml`. Key parameters include:
*   `angle_tolerance_deg`: Sensitivity for coaxial and parallel snapping.
*   `distance_tolerance`: Threshold for coaxial line snapping.
*   `max_nodes`: Limits the graph complexity during mesh simplification.

---

## 5. Research Credits
This implementation is grounded in the following methodologies:
*   **MeshNet**: For face-unit spatial and structural descriptors.
*   **PrimitiveNet**: For adversarial metric learning and region growing.
*   **CADGCL**: For B-Rep graph construction and rotation robustness.
*   **Exact Symmetry (2023)**: For geometric regularization of fitted parameters.
