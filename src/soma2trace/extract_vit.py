import numpy as np
from scipy.ndimage import uniform_filter


def compute_summary_maps(movie_20hz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 3-channel summary maps (Mean, Local Correlation, Peak-to-Noise Ratio)
    for Vision Transformer (Cellpose-SAM) segmentation.
    """
    mean_proj = np.mean(movie_20hz, axis=0)

    # Pure 8-neighbor temporal correlation map (excluding self-correlation)
    centered = movie_20hz - mean_proj[None, :, :]
    std_map = np.std(centered, axis=0) + 1e-6
    normed = centered / std_map[None, :, :]
    neighbor_avg = (uniform_filter(normed, size=(1, 3, 3)) * 9.0 - normed) / 8.0
    corr_map = np.mean(normed * neighbor_avg, axis=0)

    # Peak-to-noise ratio (PNR) map
    pnr_map = (np.percentile(movie_20hz, 99, axis=0) - mean_proj) / std_map

    def _norm01(img: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(img, [1, 99.5])
        return np.clip((img - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)

    return _norm01(mean_proj), _norm01(corr_map), _norm01(pnr_map)


def extract_vit_cellpose_sam(movie_20hz: np.ndarray, cfg: dict) -> dict:
    """
    Segment neurons using Cellpose-SAM (ViT backbone) on a 3-channel
    [Local-Correlation, PNR, Mean] summary image.
    """
    mean_p, corr_p, pnr_p = compute_summary_maps(movie_20hz)
    rgb_summary = np.stack([corr_p, pnr_p, mean_p], axis=-1)  # (H, W, 3)

    try:
        import torch
        from cellpose import models
    except ImportError as exc:
        raise ImportError(
            "Install modern ML dependencies via: pip install 'soma2trace[ml]'"
        ) from exc

    use_gpu = bool(cfg.get("use_gpu", torch.cuda.is_available()))
    model_name = cfg.get("vit_model", "cpsam")
    model = models.CellposeModel(gpu=use_gpu, pretrained_model=model_name)

    raw_diam = cfg.get("cell_diameter_px", None)
    diameter = float(raw_diam) if raw_diam is not None else None
    min_size = int(cfg.get("min_area_px", 10))

    eval_out = model.eval(
        rgb_summary,
        diameter=diameter,
        flow_threshold=float(cfg.get("flow_threshold", 0.4)),
        cellprob_threshold=float(cfg.get("cellprob_threshold", 0.0)),
        min_size=min_size,
    )
    label_img = eval_out[0]

    h, w = label_img.shape
    cell_ids = [cid for cid in np.unique(label_img) if cid > 0]
    masks = []
    for cid in cell_ids:
        m = (label_img == cid).astype(np.float32)
        # Weight pixels by PNR intensity inside the ViT mask
        weighted = m * np.maximum(pnr_p, 1e-3)
        masks.append(weighted / weighted.sum())

    masks_arr = (
        np.stack(masks, axis=0) if masks else np.zeros((0, h, w), dtype=np.float32)
    )

    return {
        "masks": masks_arr,
        "peak_z_scores": np.ones(len(masks), dtype=np.float32),
        "max_proj": pnr_p,
        "mean_proj": mean_p,
        "rgb_summary": rgb_summary,
    }