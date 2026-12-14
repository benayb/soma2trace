import numpy as np


def crop_movie(movie: np.ndarray, crop: list[int] | None) -> np.ndarray:
    if not crop:
        return movie
    y0, y1, x0, x1 = crop
    return movie[:, y0:y1, x0:x1]


def spatial_downsample(movie: np.ndarray, factor: int) -> np.ndarray:
    """Block-average spatial downsampling by integer factor (e.g., 4x)."""
    if factor <= 1:
        return movie
    t, h, w = movie.shape
    h_trim = (h // factor) * factor
    w_trim = (w // factor) * factor
    trimmed = movie[:, :h_trim, :w_trim]
    return trimmed.reshape(
        t, h_trim // factor, factor, w_trim // factor, factor
    ).mean(axis=(2, 4))


def spatial_bandpass_fft(
    movie: np.ndarray,
    low_freq_px: float = 0.005,
    high_freq_px: float = 0.5,
) -> np.ndarray:
    """
    2D FFT Gaussian spatial bandpass filter matching IDPS spatial frequency cutoffs
    (cycles/pixel). Removes background gradients < low_freq_px and high-frequency
    sensor noise > high_freq_px.
    """
    t, h, w = movie.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f_rad = np.sqrt(fy**2 + fx**2)

    # Smooth Gaussian bandpass transfer function in frequency domain
    low_pass = np.exp(-0.5 * (f_rad / high_freq_px) ** 2)
    high_pass = 1.0 - np.exp(-0.5 * (f_rad / low_freq_px) ** 2)
    bandpass_mask = (low_pass * high_pass).astype(np.complex64)

    out = np.empty_like(movie, dtype=np.float32)
    for i in range(t):
        frame_fft = np.fft.fft2(movie[i])
        out[i] = np.real(np.fft.ifft2(frame_fft * bandpass_mask))
    return out


def run_preprocessing(movie: np.ndarray, cfg: dict) -> np.ndarray:
    mov = crop_movie(movie, cfg.get("crop"))
    mov = spatial_downsample(mov, int(cfg.get("spatial_downsample", 1)))
    bp = cfg.get("bandpass", {})
    if bp.get("enabled", False):
        mov = spatial_bandpass_fft(
            mov,
            low_freq_px=float(bp["low_freq_px"]),
            high_freq_px=float(bp["high_freq_px"]),
        )
    return mov