import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from graph_laplacian import kmeans_pp, spectral_clustering_njw
from manifold_data import adjusted_rand_index, generate_manifold_dataset

st.set_page_config(
    page_title="Spectral Clustering (Normalized Cuts) Lab",
    page_icon="🕸️",
    layout="wide",
)

st.title("🕸️ Spectral Clustering: Normalized Graph Laplacian vs. K-Means")
st.markdown(
    "From-scratch **Ng-Jordan-Weiss Spectral Clustering** built with **Python**, **NumPy**,"
    " **Matplotlib**, and **Streamlit** using the symmetric normalized Laplacian"
    " $L_{\\text{sym}} = I - D^{-1/2} W D^{-1/2}$, eigengap inspection, and K-Means++ embedding."
)

with st.sidebar:
  st.header("Graph & Manifold Controls")
  preset = st.selectbox(
      "Non-Convex Dataset",
      ["Two Moons", "Concentric Circles", "Three Spirals"],
      index=0,
  )
  n_samples = st.slider("Samples (N)", 120, 360, 240, 20)
  noise = st.slider("Coordinate Noise", 0.02, 0.16, 0.06, 0.01)
  graph_type = st.selectbox("Affinity Graph", ["rbf", "knn"], index=1)
  sigma = st.slider("RBF Bandwidth (σ)", 0.10, 0.90, 0.30, 0.05)
  n_neighbors = st.slider("k-NN Neighbors (k)", 4, 24, 10, 1)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

X, y_true, k = generate_manifold_dataset(preset=preset, n_samples=n_samples, noise=noise, seed=int(seed))
km_labels, km_centers = kmeans_pp(X, k=k, seed=int(seed))
sc_res = spectral_clustering_njw(
    X,
    k=k,
    graph_type=graph_type,
    sigma=sigma,
    n_neighbors=n_neighbors,
    seed=int(seed),
)

ari_sc = adjusted_rand_index(y_true, sc_res["labels"])
ari_km = adjusted_rand_index(y_true, km_labels)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Spectral Clustering ARI", f"{ari_sc:.3f}", delta=f"{ari_sc - ari_km:+.3f} vs K-Means")
m2.metric("Standard K-Means ARI", f"{ari_km:.3f}")
m3.metric("Eigengap Suggested K", f"{sc_res['suggested_k']}", delta=f"True K = {k}")
m4.metric("Spectral Runtime", f"{sc_res['runtime_ms']:.2f} ms")

col_sc, col_km = st.columns(2)
cmap = plt.get_cmap("tab10")

with col_sc:
  st.subheader("1. Spectral Clustering (Normalized Cuts)")
  fig1, ax1 = plt.subplots(figsize=(5.8, 4.3), dpi=120)
  ax1.scatter(X[:, 0], X[:, 1], c=sc_res["labels"], cmap="tab10", s=34, edgecolor="white", linewidth=0.4)
  ax1.set_title(f"{preset} — Spectral (ARI = {ari_sc:.3f})", fontsize=10.1, fontweight="bold")
  ax1.set_xlabel("x₁")
  ax1.set_ylabel("x₂")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.14)
  st.pyplot(fig1)
  plt.close(fig1)

with col_km:
  st.subheader("2. Standard K-Means++ (Euclidean Space)")
  fig2, ax2 = plt.subplots(figsize=(5.8, 4.3), dpi=120)
  ax2.scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=34, edgecolor="white", linewidth=0.4)
  ax2.scatter(km_centers[:, 0], km_centers[:, 1], c="#111827", marker="X", s=110, label="Centroids")
  ax2.set_title(f"{preset} — K-Means++ (ARI = {ari_km:.3f})", fontsize=10.1, fontweight="bold")
  ax2.set_xlabel("x₁")
  ax2.set_ylabel("x₂")
  ax2.legend(fontsize=8.0, loc="upper right")
  ax2.grid(True, linestyle="--", alpha=0.35)
  fig2.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.14)
  st.pyplot(fig2)
  plt.close(fig2)

col_eig, col_emb = st.columns(2)

with col_eig:
  st.subheader("3. Laplacian Eigenvalue Spectrum (Eigengap)")
  fig3, ax3 = plt.subplots(figsize=(5.8, 3.8), dpi=120)
  top_eigs = sc_res["eigvals"][:10]
  idx_e = np.arange(1, len(top_eigs) + 1)
  ax3.plot(idx_e, top_eigs, marker="o", linewidth=2.2, color="#2563eb", label="λᵢ of L_sym")
  ax3.axvline(k + 0.5, color="#dc2626", linestyle="--", linewidth=1.4, label=f"Cut at K={k}")
  ax3.set_xticks(idx_e)
  ax3.set_xlabel("Eigenvalue Index i")
  ax3.set_ylabel("λᵢ")
  ax3.set_title("First 10 Eigenvalues of L_sym", fontsize=10.1, fontweight="bold")
  ax3.legend(fontsize=8.0, loc="upper left")
  ax3.grid(True, linestyle="--", alpha=0.35)
  fig3.subplots_adjust(left=0.12, right=0.96, top=0.89, bottom=0.15)
  st.pyplot(fig3)
  plt.close(fig3)

with col_emb:
  st.subheader("4. Spectral Embedding (First 2 Normalized Eigenvectors)")
  fig4, ax4 = plt.subplots(figsize=(5.8, 3.8), dpi=120)
  emb = sc_res["embedding"]
  ax4.scatter(emb[:, 0], emb[:, 1], c=sc_res["labels"], cmap="tab10", s=30, alpha=0.85, edgecolor="white", linewidth=0.3)
  ax4.set_xlabel("v₁ (Normalized)")
  ax4.set_ylabel("v₂ (Fiedler, Normalized)")
  ax4.set_title("Linearly Separable Spectral Space", fontsize=10.1, fontweight="bold")
  ax4.grid(True, linestyle="--", alpha=0.35)
  fig4.subplots_adjust(left=0.12, right=0.96, top=0.89, bottom=0.15)
  st.pyplot(fig4)
  plt.close(fig4)
