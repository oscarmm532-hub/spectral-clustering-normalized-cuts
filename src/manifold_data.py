from math import comb
import numpy as np


def generate_manifold_dataset(
    preset: str = "Two Moons",
    n_samples: int = 240,
    noise: float = 0.06,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int]:
  """Genera variedades 2D no convexas con etiquetas verdaderas."""
  rng = np.random.default_rng(seed)

  if preset == "Two Moons":
    n1 = n_samples // 2
    n2 = n_samples - n1
    t1 = np.linspace(0.0, np.pi, n1)
    t2 = np.linspace(0.0, np.pi, n2)
    X1 = np.column_stack([np.cos(t1), np.sin(t1)])
    X2 = np.column_stack([1.0 - np.cos(t2), 0.5 - np.sin(t2)])
    X = np.vstack([X1, X2]) + rng.normal(0.0, noise, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)])
    k = 2

  elif preset == "Concentric Circles":
    n1 = n_samples // 2
    n2 = n_samples - n1
    t1 = rng.uniform(0.0, 2.0 * np.pi, size=n1)
    t2 = rng.uniform(0.0, 2.0 * np.pi, size=n2)
    X1 = np.column_stack([0.45 * np.cos(t1), 0.45 * np.sin(t1)])
    X2 = np.column_stack([1.05 * np.cos(t2), 1.05 * np.sin(t2)])
    X = np.vstack([X1, X2]) + rng.normal(0.0, noise * 0.85, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n1, dtype=int), np.ones(n2, dtype=int)])
    k = 2

  else:  # "Three Spirals"
    k = 3
    per_arm = n_samples // k
    pts, lbls = [], []
    for c in range(k):
      n_c = per_arm if c < k - 1 else n_samples - per_arm * (k - 1)
      r = np.linspace(0.18, 1.25, n_c)
      theta = np.linspace(0.0, 2.1 * np.pi, n_c) + c * (2.0 * np.pi / k)
      arm = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
      pts.append(arm + rng.normal(0.0, noise * 0.65, size=(n_c, 2)))
      lbls.append(np.full(n_c, c, dtype=int))
    X = np.vstack(pts)
    y = np.concatenate(lbls)

  # Estandarizar ligeramente para estabilidad del ancho de banda sigma
  X = (X - np.mean(X, axis=0)) / np.maximum(np.std(X, axis=0), 1e-8)
  return X, y, k


def adjusted_rand_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
  """Calcula el Adjusted Rand Index (ARI) desde cero."""
  n = len(y_true)
  classes = np.unique(y_true)
  clusters = np.unique(y_pred)

  contingency = np.zeros((len(classes), len(clusters)), dtype=int)
  for i, c in enumerate(classes):
    for j, k in enumerate(clusters):
      contingency[i, j] = int(np.sum((y_true == c) & (y_pred == k)))

  sum_comb_ij = sum(comb(int(v), 2) for v in contingency.ravel() if v >= 2)
  sum_comb_a = sum(comb(int(v), 2) for v in np.sum(contingency, axis=1) if v >= 2)
  sum_comb_b = sum(comb(int(v), 2) for v in np.sum(contingency, axis=0) if v >= 2)
  total_comb = comb(n, 2)

  expected = (sum_comb_a * sum_comb_b) / max(total_comb, 1)
  max_index = 0.5 * (sum_comb_a + sum_comb_b)
  denom = max_index - expected
  if abs(denom) < 1e-12:
    return 1.0 if sum_comb_ij == expected else 0.0
  return float((sum_comb_ij - expected) / denom)
