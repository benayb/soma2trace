from soma2trace.extract_classic import extract_pca_ica
from soma2trace.io import generate_synthetic_1p_movie
from soma2trace.motion import motion_correct_multiday
from soma2trace.preprocess import run_preprocessing
from soma2trace.traces import extract_20hz_traces


def test_end_to_end_classic_synthetic(tmp_path):
    movie, _ = generate_synthetic_1p_movie(
        n_frames=200, height=64, width=64, n_neurons=10, fps=20.0, seed=0
    )

    pre_cfg = {
        "crop": None,
        "spatial_downsample": 1,
        "bandpass": {"enabled": True, "low_freq_px": 0.005, "high_freq_px": 0.5},
    }
    day1 = run_preprocessing(movie[:100], pre_cfg)
    day2 = run_preprocessing(movie[100:], pre_cfg)

    corrected, qc = motion_correct_multiday(
        [day1, day2],
        {"rounds": 2, "max_shifts": [8, 8], "max_allowed_dislocation_um": 5.0},
        pixel_size_um=1.0,
        work_dir=tmp_path,
    )
    assert corrected.shape == (200, 64, 64)
    assert qc["all_passed"] is True

    ext = extract_pca_ica(
        corrected,
        fps_raw=20.0,
        cfg={"downsample_hz": 5.0, "n_pcs": 40, "n_ics": 20, "min_area_px": 5},
    )
    assert ext["masks"].shape[0] > 0

    f_raw, dff = extract_20hz_traces(corrected, ext["masks"])
    assert f_raw.shape == (ext["masks"].shape[0], 200)
    assert dff.shape == f_raw.shape