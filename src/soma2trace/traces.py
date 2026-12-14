import numpy as np


def extract_20hz_traces(
    movie_20hz: np.ndarray,
    masks: np.ndarray,
    demix_overlapping: bool = False,
    baseline_percentile: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply spatial masks (N_cells, H, W) to the full-rate 20 Hz motion-corrected movie
    (T, H, W) to extract single-cell raw fluorescence and dF/F traces (N_cells, T).
    """
    t, h, w = movie_20hz.shape
    n_cells = masks.shape[0]
    if n_cells == 0:
        return np.zeros((0, t), dtype=np.float32), np.zeros((0, t), dtype=np.float32)

    Y = movie_20hz.reshape(t, h * w)          # (T, P)
    W_mat = masks.reshape(n_cells, h * w)     # (N, P)

    if demix_overlapping:
        # Ridge-regularized spatial demixing to separate overlapping 1P footprints
        gram = W_mat @ W_mat.T + 1e-3 * np.eye(n_cells, dtype=np.float32)
        f_raw = np.linalg.solve(gram, W_mat @ Y.T)
    else:
        # Exact CIAtah weighted spatial projection onto 20 Hz movie
        f_raw = W_mat @ Y.T

    f0 = np.percentile(f_raw, baseline_percentile, axis=1, keepdims=True)
    f0 = np.maximum(np.abs(f0), 1e-6)
    dff = (f_raw - f0) / f0

    return f_raw.astype(np.float32), dff.astype(np.float32)