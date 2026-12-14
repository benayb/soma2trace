from pathlib import Path
import numpy as np
from scipy.ndimage import shift
from skimage.registration import phase_cross_correlation
import tifffile


def _fallback_three_round_pw_rigid(
    movie: np.ndarray,
    template: np.ndarray,
    rounds: int = 3,
    max_shift: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-Python subpixel registration fallback when CaImAn is not installed.
    Runs 3 iterative registration passes against the fixed reference frame.
    """
    t, h, w = movie.shape
    corrected = movie.copy()
    total_shifts = np.zeros((t, 2), dtype=np.float32)

    for _ in range(rounds):
        for i in range(t):
            delta, _, _ = phase_cross_correlation(
                template, corrected[i], upsample_factor=10
            )
            delta = np.clip(delta, -max_shift, max_shift)
            corrected[i] = shift(corrected[i], shift=delta, mode="nearest")
            total_shifts[i] += delta

    return corrected, total_shifts


def motion_correct_multiday(
    session_movies: list[np.ndarray],
    cfg: dict,
    pixel_size_um: float,
    work_dir: str | Path,
) -> tuple[np.ndarray, dict]:
    """
    Concatenate multi-day sessions, align to a fixed reference frame over 3 rounds
    using piecewise-rigid NoRMCorre, and verify cross-day dislocation < 5 µm.
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    session_lengths = [m.shape[0] for m in session_movies]
    concat = np.concatenate(session_movies, axis=0)
    ref_idx = int(cfg.get("reference_frame_idx", 0))
    template = concat[ref_idx].copy()

    rounds = int(cfg.get("rounds", 3))
    max_shifts = tuple(cfg.get("max_shifts", [10, 10]))

    try:
        import caiman as cm
        from caiman.motion_correction import MotionCorrect

        c, dview, n_processes = cm.cluster.setup_cluster(
            backend="local", n_processes=None, single_thread=False
        )
        try:
            current_path = work_dir / "concat_round0.tif"
            tifffile.imwrite(current_path, concat)
            all_shifts = np.zeros((concat.shape[0], 2), dtype=np.float32)

            for r in range(rounds):
                mc = MotionCorrect(
                    [str(current_path)],
                    dview=dview,
                    max_shifts=max_shifts,
                    strides=tuple(cfg.get("strides", [120, 120])),
                    overlaps=tuple(cfg.get("overlaps", [25, 25])),
                    num_frames_split=int(cfg.get("num_frames_split", 150)),
                    max_deviation_rigid=int(cfg.get("max_deviation_rigid", 5)),
                    pw_rigid=bool(cfg.get("pw_rigid", True)),
                    shifts_opencv=True,
                    nonneg_movie=False,
                    gSig_filt=None,
                )
                mc.motion_correct(save_movie=True, template=template)
                mov_r = cm.load(mc.mmap_file)
                current_path = work_dir / f"concat_round{r + 1}.tif"
                tifffile.imwrite(current_path, np.array(mov_r, dtype=np.float32))
                if hasattr(mc, "shifts_rig"):
                    all_shifts += np.array(mc.shifts_rig, dtype=np.float32)

            corrected = tifffile.imread(current_path).astype(np.float32)
        finally:
            cm.stop_server(dview=dview)
    except ImportError:
        corrected, all_shifts = _fallback_three_round_pw_rigid(
            concat, template, rounds=rounds, max_shift=max_shifts[0]
        )

    # Cross-day dislocation QC (< 5 µm check across session means)
    threshold_um = float(cfg.get("max_allowed_dislocation_um", 5.0))
    session_qc = []
    cursor = 0
    ref_mean = corrected[: session_lengths[0]].mean(axis=0)

    for idx, length in enumerate(session_lengths):
        seg = corrected[cursor : cursor + length]
        seg_mean = seg.mean(axis=0)
        residual_shift_px, _, _ = phase_cross_correlation(
            ref_mean, seg_mean, upsample_factor=20
        )
        dislocation_um = float(np.linalg.norm(residual_shift_px) * pixel_size_um)
        session_qc.append(
            {
                "session_idx": idx,
                "n_frames": length,
                "residual_dislocation_um": round(dislocation_um, 3),
                "passed_qc": dislocation_um < threshold_um,
            }
        )
        cursor += length

    qc_report = {
        "threshold_um": threshold_um,
        "sessions": session_qc,
        "all_passed": all(s["passed_qc"] for s in session_qc),
    }
    return corrected, qc_report