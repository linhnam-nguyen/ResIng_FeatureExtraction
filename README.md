# CAD Feature Extraction Project

This project implements a modular pipeline for recognizing and segmenting mechanical objects into parametric CAD features.

## Project Structure

- `src/`: Core logic
  - `models/`: GNN architectures (CADGNN, SemanticGNN)
  - `processing/`: Data ingestion (BRep extraction, ABC preprocessing)
  - `core/`: Geometric algorithms (Segmentation, Symmetry, B-Rep generation)
  - `pipeline.py`: The unified `CADFeatureExtractor` class
- `scripts/`: Entry points for training, evaluation, and inference
- `config/`: System configuration and tolerances
- `tests/`: Unit and integration tests

## Setup and Usage

1. **Install dependencies**: `pip install -r requirements.txt` (including `trimesh`, `torch`, `torch_geometric`, `networkx`, `pyyaml`)
2. **Preprocessing**: `python src/processing/preprocessor.py`
3. **Training**: `python scripts/train.py`
4. **Inference**: `python scripts/final_report.py`
