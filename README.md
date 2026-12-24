# Spectral Clustering: Normalized Graph Laplacian vs. K-Means

A from-scratch **Ng-Jordan-Weiss Spectral Clustering** workstation built with **Python**, **NumPy**, **Matplotlib**, and **Streamlit** using the symmetric normalized graph Laplacian ($L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$), eigengap analysis, and **K-Means++** in the normalized eigenvector embedding, benchmarked directly against standard Euclidean **K-Means++** on non-convex manifolds.

🚀 **Live Demo:** [Try the Spectral Clustering Lab Here](https://oscar-spectral-clustering-cuts.streamlit.app/)

## Modular Spectral Clustering Architecture
```mermaid
flowchart LR
    A["Non-Convex 2D Manifolds<br/>Moons • Circles • Spirals"] --> B["Affinity Graph (W)<br/>Dense RBF or Symmetric k-NN"]
    B --> C["Normalized Laplacian<br/>L_sym = I - D⁻¹/²WD⁻¹/²"]
    C --> D["Eigendecomposition & Eigengap<br/>Row-Normalized Top-K Eigenvectors"]
    D --> E["K-Means++ Embedding<br/>ARI vs. Euclidean K-Means++"]
```

## Project Structure
* `src/graph_laplacian.py` — Implements pairwise squared distances, dense RBF and symmetric k-NN affinity matrices ($W$), the symmetric normalized Laplacian ($L_{\text{sym}}$), from-scratch **K-Means++**, and the **Ng-Jordan-Weiss** clustering pipeline with eigengap estimation.
* `src/manifold_data.py` — Generates standardized non-convex 2D benchmarks (`Two Moons`, `Concentric Circles`, and `Three Spirals`) and computes the **Adjusted Rand Index (ARI)** from scratch.
* `app.py` — Interactive Streamlit workstation with controls for dataset geometry, sample count ($N$), coordinate noise, graph type (RBF vs. k-NN), bandwidth ($\sigma$), and neighbor count ($k$), plotting side-by-side clustering results, the first 10 eigenvalues of $L_{\text{sym}}$, and the 2D spectral embedding.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Graph Construction Flexibility:** Compares dense RBF affinity graphs against sparse symmetric k-NN graphs to show how local connectivity governs manifold separation.
* **Eigengap Heuristic & Spectral Embedding:** Visualizes the smallest eigenvalues of $L_{\text{sym}}$ to highlight natural cluster cuts and projects non-convex structures into a linearly separable space.
* **From-Scratch Evaluation:** Computes both **K-Means++** and **Adjusted Rand Index (ARI)** natively in Python/NumPy with zero black-box ML dependencies.
<img width="932" height="386" alt="image" src="https://github.com/user-attachments/assets/4a0c38d6-517d-4abe-b293-28e8e9f84e29" />

