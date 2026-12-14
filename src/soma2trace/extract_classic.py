import numpy as np
from scipy.ndimage import gaussian_filter, label
from sklearn.decomposition import FastICA, TruncatedSVD


def temporal_downsample_dff(
    movie_20hz: np.ndarray, fps_raw: float, target_hz: float
) -> np.ndarray:
    """Downsample movie temporally (e.g., 20 Hz -> 5 Hz) and compute pixel-wise dF/F."""
    factor = max(1, int(round(fps_raw / target_hz)))
    t, h, w = movie_20hz.shape
    t_trim = (t // factor) * factor
    mov_ds = movie_20hz[:t_trim].reshape(t_trim // factor, factor, h, w).mean(axis=1)

    f0 = np.percentile(mov_ds, 10, axis=0, keepdims=True)
    f0 = np.maximum(f0, 1e-6)
    return (mov_ds - f0) / f0


def extract_pca_ica(movie_20hz: np.ndarray, fps_raw: float, cfg: dict) -> dict:
    """
    Spatiotemporal PCA-ICA cell extraction (Mukamel et al., 2009 / CIAtah style):
    1. Downsample to 5 Hz & compute dF/F
    2. Reduce to N_PCs (default 300)
    3. Run FastICA for N_ICs (default 100)
    4. Threshold & keep largest connected component per IC as candidate cell mask
    """
    dff_5hz = temporal_downsample_dff(
        movie_20hz, fps_raw=fps_raw, target_hz=float(cfg.get("downsample_hz", 5.0))
    )
    t_ds, h, w = dff_5hz.shape
    X = dff_5hz.reshape(t_ds, h * w)  # (T, P)
    X -= X.mean(axis=0, keepdims=True)

    max_components = min(t_ds - 1, h * w - 1)
    n_pcs = min(int(cfg.get("n_pcs", 300)), max_components)
    n_ics = min(int(cfg.get("n_ics", 100)), n_pcs)

    svd = TruncatedSVD(n_components=n_pcs, random_state=42)
    # Spatial PCs: (P, n_pcs)
    spatial_pcs = svd.fit_transform(X.T)

    ica = FastICA(n_components=n_ics, random_state=42, max_iter=500, tol=1e-3)
    spatial_ics = ica.fit_transform(spatial_pcs)  # (P, n_ics)

    min_area = int(cfg.get("min_area_px", 15))
    max_area = int(cfg.get("max_area_px", 400))

    masks = []
    scores = []
    for k in range(n_ics):
        ic_map = spatial_ics[:, k].reshape(h, w)
        # Ensure positive skewness (calcium transients are positive deflections)
        if np.mean(ic_map**3) < 0:
            ic_map = -ic_map
        ic_smooth = gaussian_filter(ic_map, sigma=1.0)
        z = (ic_smooth - ic_smooth.mean()) / (ic_smooth.std() + 1e-8)

        binary = z > 3.0
        labeled, n_obj = label(binary)
        if n_obj == 0:
            continue

        # Keep largest contiguous soma blob
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        best_lbl = int(np.argmax(sizes))
        area = int(sizes[best_lbl])

        if min_area <= area <= max_area:
            clean_mask = np.where(labeled == best_lbl, np.maximum(ic_smooth, 0), 0.0)
            norm = clean_mask.sum()
            if norm > 0:
                masks.append((clean_mask / norm).astype(np.float32))
                scores.append(float(z[labeled == best_lbl].max()))

    if not masks:
        masks_arr = np.zeros((0, h, w), dtype=np.float32)
    else:
        order = np.argsort(scores)[::-1]
        masks_arr = np.stack([masks[i] for i in order], axis=0)
        scores = [scores[i] for i in order]

    return {
        "masks": masks_arr,
        "peak_z_scores": np.array(scores, dtype=np.float32),
        "max_proj": np.max(dff_5hz, axis=0).astype(np.float32),
        "mean_proj": np.mean(movie_20hz, axis=0).astype(np.float32),
    }