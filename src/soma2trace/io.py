from pathlib import Path
import h5py
import numpy as np
import tifffile


def load_movie(path: str | Path) -> np.ndarray:
    """Load calcium imaging movie (T, H, W) as float32 from .tif, .h5, or .isxd."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext in {".tif", ".tiff"}:
        return tifffile.imread(path).astype(np.float32)

    if ext in {".h5", ".hdf5"}:
        with h5py.File(path, "r") as f:
            key = "mov" if "mov" in f else list(f.keys())[0]
            return f[key][:].astype(np.float32)

    if ext == ".isxd":
        try:
            import isx
        except ImportError as exc:
            raise ImportError(
                "Inscopix Python API ('isx') is required to read .isxd files."
            ) from exc
        mov = isx.Movie.read(str(path))
        n_frames = mov.timing.num_samples
        h, w = mov.spacing.num_pixels
        out = np.empty((n_frames, h, w), dtype=np.float32)
        for i in range(n_frames):
            out[i] = mov.get_frame_data(i)
        return out

    raise ValueError(f"Unsupported movie format: {ext}")


def save_h5(path: str | Path, datasets: dict[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for k, v in datasets.items():
            f.create_dataset(k, data=v, compression="gzip", compression_opts=4)


def generate_synthetic_1p_movie(
    n_frames: int = 600,
    height: int = 128,
    width: int = 128,
    n_neurons: int = 25,
    fps: float = 20.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a realistic 1P synthetic movie with motion drift, neuropil, and GCaMP transients."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]

    # Spatial footprints (overlapping 2D Gaussians)
    footprints = np.zeros((n_neurons, height, width), dtype=np.float32)
    centers = rng.uniform(16, height - 16, size=(n_neurons, 2))
    for i, (cy, cx) in enumerate(centers):
        sigma = rng.uniform(2.8, 4.2)
        g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma**2))
        footprints[i] = g / g.max()

    # Calcium transients (exponential decay tau = 0.4s)
    tau_frames = 0.4 * fps
    kernel = np.exp(-np.arange(int(5 * tau_frames)) / tau_frames)
    traces = np.zeros((n_neurons, n_frames), dtype=np.float32)
    for i in range(n_neurons):
        spikes = rng.poisson(0.015, size=n_frames).astype(np.float32)
        traces[i] = np.convolve(spikes, kernel, mode="same") * rng.uniform(1.5, 3.5)

    # Low-frequency 1P neuropil background + blood vessel shadow
    vessel = 1.0 - 0.35 * np.exp(-((xx - 0.65 * width - 0.15 * yy) ** 2) / 18.0)
    bg = 100.0 * vessel[None, :, :] * (
        1.0 + 0.08 * np.sin(np.linspace(0, 6 * np.pi, n_frames))[:, None, None]
    )

    clean = np.tensordot(traces.T, footprints, axes=([1], [0])) * 45.0 + bg

    # Inject rigid motion drift + shot noise
    movie = np.empty_like(clean)
    dx_drift = np.cumsum(rng.normal(0, 0.12, size=n_frames)).clip(-5, 5)
    dy_drift = np.cumsum(rng.normal(0, 0.12, size=n_frames)).clip(-5, 5)
    from scipy.ndimage import shift

    for t in range(n_frames):
        shifted = shift(clean[t], shift=(dy_drift[t], dx_drift[t]), mode="nearest")
        movie[t] = shifted + rng.normal(0, 6.0, size=(height, width))

    return movie.astype(np.float32), footprints