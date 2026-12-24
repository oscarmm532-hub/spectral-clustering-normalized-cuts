import time
import numpy as np


def pairwise_sq_distances(X: np.ndarray) -> np.ndarray:
  """Matriz de distancias euclidianas al cuadrado."""
  x2 = np.sum(X**2, axis=1, keepdims=True)
  return np.maximum(x2 + x2.T - 2.0 * (X @ X.T), 0.0)


def build_affinity_matrix(
    X: np.ndarray,
    graph_type: str = "rbf",
    sigma: float = 0.25,
    n_neighbors: int = 10,
) -> np.ndarray:
  """Construye la matriz de afinidad simétrica W (RBF denso o k-NN simétrico)."""
  sq_d = pairwise_sq_distances(X)
  n = len(X)
  W_rbf = np.exp(-sq_d / (2.0 * max(sigma, 1e-4) ** 2))
  np.fill_diagonal(W_rbf, 0.0)

  if graph_type == "rbf":
    return W_rbf

  # Grafo k-NN simétrico (mutual/union simetrizado) ponderado por RBF
  k = min(max(n_neighbors, 2), n - 1)
  mask = np.zeros((n, n), dtype=float)
  for i in range(n):
    nn_idx = np.argsort(sq_d[i])[1 : k + 1]
    mask[i, nn_idx] = 1.0
  sym_mask = np.maximum(mask, mask.T)
  return W_rbf * sym_mask


def compute_normalized_laplacian(W: np.ndarray) -> np.ndarray:
  """Laplaciano normalizado simétrico: L_sym = I - D^(-1/2) W D^(-1/2)."""
  deg = np.sum(W, axis=1)
  inv_sqrt_deg = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
  S = (inv_sqrt_deg[:, None] * W) * inv_sqrt_deg[None, :]
  L_sym = np.eye(len(W)) - S
  return 0.5 * (L_sym + L_sym.T)


def kmeans_pp(
    X: np.ndarray,
    k: int,
    max_iter: int = 100,
    n_init: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Implementación desde cero de K-Means++ con múltiples reinicios."""
  rng = np.random.default_rng(seed)
  n = len(X)
  best_labels = np.zeros(n, dtype=int)
  best_centers = np.zeros((k, X.shape[1]), dtype=float)
  best_inertia = np.inf

  for _ in range(n_init):
    centers = np.empty((k, X.shape[1]), dtype=float)
    first = int(rng.integers(0, n))
    centers[0] = X[first]

    for c in range(1, k):
      dists = np.min(
          np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2),
          axis=1,
      )
      total = float(np.sum(dists))
      if total <= 1e-12:
        centers[c] = X[int(rng.integers(0, n))]
      else:
        probs = dists / total
        centers[c] = X[int(rng.choice(n, p=probs))]

    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
      d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
      new_labels = np.argmin(d2, axis=1)
      if np.array_equal(new_labels, labels):
        break
      labels = new_labels
      for j in range(k):
        mask = labels == j
        if np.any(mask):
          centers[j] = np.mean(X[mask], axis=0)

    inertia = float(np.sum((X - centers[labels]) ** 2))
    if inertia < best_inertia:
      best_inertia = inertia
      best_labels = labels.copy()
      best_centers = centers.copy()

  return best_labels, best_centers


def spectral_clustering_njw(
    X: np.ndarray,
    k: int = 2,
    graph_type: str = "rbf",
    sigma: float = 0.25,
    n_neighbors: int = 10,
    seed: int = 42,
) -> dict:
  """Algoritmo de Ng-Jordan-Weiss (Spectral Clustering con L_sym)."""
  t0 = time.perf_counter()
  W = build_affinity_matrix(X, graph_type=graph_type, sigma=sigma, n_neighbors=n_neighbors)
  L_sym = compute_normalized_laplacian(W)

  eigvals, eigvecs = np.linalg.eigh(L_sym)
  order = np.argsort(eigvals)
  eigvals = np.maximum(eigvals[order], 0.0)
  eigvecs = eigvecs[:, order]

  # Embedding con los K autovectores más pequeños + normalización por filas
  U = eigvecs[:, :k]
  row_norms = np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
  Y = U / row_norms

  labels, _ = kmeans_pp(Y, k=k, seed=seed)
  elapsed_ms = (time.perf_counter() - t0) * 1000.0

  # Heurística eigengap sobre los primeros 10 autovalores
  top_vals = eigvals[: min(10, len(eigvals))]
  gaps = np.diff(top_vals)
  suggested_k = int(np.argmax(gaps) + 1) if len(gaps) > 0 else k

  return {
      "labels": labels,
      "W": W,
      "eigvals": eigvals,
      "embedding": Y,
      "raw_eigvecs": U,
      "suggested_k": suggested_k,
      "runtime_ms": float(elapsed_ms),
  }
