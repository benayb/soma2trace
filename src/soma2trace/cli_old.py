from pathlib import Path
import json
import click
import numpy as np

from .config import load_config
from .extract_classic import extract_pca_ica
from .extract_vit import extract_vit_cellpose_sam
from .io import load_movie, save_h5
from .motion import motion_correct_multiday
from .preprocess import run_preprocessing
from .traces import extract_20hz_traces


@click.group()
def main():
    """soma2trace: Unified 1P/2P Calcium Imaging Pipeline."""


@main.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def run(config: str):
    """Run end-to-end preprocessing, motion correction, cell extraction, and 20 Hz traces."""
    cfg = load_config(config)
    exp = cfg["experiment"]
    out_dir = Path(exp["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"[1/4] Loading & preprocessing {len(exp['sessions'])} sessions...")
    preproc_sessions = [
        run_preprocessing(load_movie(p), cfg["preprocessing"]) for p in exp["sessions"]
    ]

    click.echo("[2/4] Running 3-round piecewise-rigid motion correction...")
    mov_20hz, qc_report = motion_correct_multiday(
        preproc_sessions,
        cfg["motion_correction"],
        pixel_size_um=float(exp["pixel_size_um"]),
        work_dir=out_dir / "motion_work",
    )
    (out_dir / "motion_qc.json").write_text(json.dumps(qc_report, indent=2))
    click.echo(f"      Cross-day QC all_passed = {qc_report['all_passed']}")

    mode = exp.get("mode", "classic")
    click.echo(f"[3/4] Extracting candidate cells using mode='{mode}'...")
    if mode == "classic":
        ext = extract_pca_ica(mov_20hz, fps_raw=float(exp["fps_raw"]), cfg=cfg["extraction"])
    elif mode == "modern_vit":
        ext = extract_vit_cellpose_sam(mov_20hz, cfg=cfg["extraction"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    click.echo(f"[4/4] Extracting 20 Hz traces for {ext['masks'].shape[0]} candidate ROIs...")
    f_raw, dff = extract_20hz_traces(
        mov_20hz,
        ext["masks"],
        demix_overlapping=bool(cfg["extraction"].get("demix_overlapping", False)),
        baseline_percentile=float(cfg["traces"].get("baseline_percentile", 8.0)),
    )

    save_h5(
        out_dir / "pipeline_results.h5",
        {
            "mov_20hz": mov_20hz,
            "masks": ext["masks"],
            "max_proj": ext["max_proj"],
            "mean_proj": ext["mean_proj"],
            "f_raw_20hz": f_raw,
            "dff_20hz": dff,
        },
    )
    click.echo(f"Done! Results saved to {out_dir / 'pipeline_results.h5'}")


if __name__ == "__main__":
    main()