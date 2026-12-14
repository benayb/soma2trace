import json
from pathlib import Path
import subprocess
import sys
import click

from .config import load_config
from .extract_classic import extract_pca_ica
from .extract_vit import extract_vit_cellpose_sam
from .io import load_movie, save_h5
from .motion import motion_correct_multiday
from .preprocess import run_preprocessing
from .traces import extract_20hz_traces


@click.group()
def main():
    """soma2trace: 1P/2P Calcium Imaging Cell Curation Studio."""


@main.command()
@click.option("--port", default=8501, show_default=True, help="Local port for the GUI.")
def ui(port: int):
    """Launch the soma2trace local GUI in your default browser."""
    app_path = Path(__file__).resolve().parent / "app.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(port),
            "--server.headless",
            "false",
            "--browser.gatherUsageStats",
            "false",
        ],
        check=True,
    )


@main.command()
def desktop():
    """Launch soma2trace in a standalone native desktop window."""
    from .desktop import launch_desktop_gui

    launch_desktop_gui()


@main.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
def run(config: str):
    """Run headless batch preprocessing, motion correction, cell extraction, and trace projection."""
    cfg = load_config(config)
    exp = cfg["experiment"]
    out_dir = Path(exp["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"[1/4] Loading & preprocessing {len(exp['sessions'])} sessions...")
    preproc_sessions = [
        run_preprocessing(load_movie(p), cfg["preprocessing"]) for p in exp["sessions"]
    ]

    click.echo("[2/4] Running piecewise-rigid motion correction...")
    mov_full, qc_report = motion_correct_multiday(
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
        ext = extract_pca_ica(
            mov_full, fps_raw=float(exp["fps_raw"]), cfg=cfg["extraction"]
        )
    elif mode == "modern_vit":
        ext = extract_vit_cellpose_sam(mov_full, cfg=cfg["extraction"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    click.echo(
        f"[4/4] Extracting {exp['fps_raw']} Hz traces for {ext['masks'].shape[0]} candidate ROIs..."
    )
    f_raw, dff = extract_20hz_traces(
        mov_full,
        ext["masks"],
        demix_overlapping=bool(cfg["extraction"].get("demix_overlapping", False)),
        baseline_percentile=float(cfg["traces"].get("baseline_percentile", 8.0)),
    )

    save_h5(
        out_dir / "pipeline_results.h5",
        {
            "mov_full": mov_full,
            "masks": ext["masks"],
            "max_proj": ext["max_proj"],
            "mean_proj": ext["mean_proj"],
            "f_raw": f_raw,
            "dff": dff,
        },
    )
    click.echo(f"Done! Results saved to {out_dir / 'pipeline_results.h5'}")


if __name__ == "__main__":
    main()