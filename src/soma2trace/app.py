import numpy as np
import plotly.graph_objects as go
import streamlit as st
import yaml

from soma2trace.extract_classic import extract_pca_ica
from soma2trace.extract_vit import extract_vit_cellpose_sam
from soma2trace.io import generate_synthetic_1p_movie, load_movie, save_h5
from soma2trace.motion import motion_correct_multiday
from soma2trace.preprocess import run_preprocessing
from soma2trace.traces import extract_20hz_traces


def _pick_local_files() -> list[str]:
    """Open native OS file dialog to select local .isxd/.tif/.h5 files without copying."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        files = filedialog.askopenfilenames(
            title="Select Calcium Imaging Sessions",
            filetypes=[
                ("Microscopy Movies", "*.isxd *.tif *.tiff *.h5 *.hdf5"),
                ("All Files", "*.*"),
            ],
        )
        root.destroy()
        return list(files)
    except Exception as exc:
        st.warning(f"Native file dialog unavailable in headless/cloud mode ({exc}). Enter paths manually.")
        return []


def render_app() -> None:
    st.set_page_config(page_title="soma2trace — 1P/2P Calcium Pipeline", layout="wide")
    st.title("soma2trace: 1P/2P Calcium Imaging Cell Curation Studio")

    if "session_paths" not in st.session_state:
        st.session_state["session_paths"] = ""

    tab_run, tab_curate = st.tabs(
        ["1. Configure & Run Pipeline", "2. Interactive ROI Curation"]
    )

    # ---------------------------------------------------------------------
    # TAB 1: FULL PARAMETER CONFIGURATION & EXECUTION
    # ---------------------------------------------------------------------
    with tab_run:
        col_cfg, col_main = st.columns([1.2, 1.8])

        with col_cfg:
            st.subheader("Pipeline Parameters")

            engine = st.radio(
                "Extraction Engine",
                [
                    "Classic (Bandpass + 3x NoRMCorre + PCA-ICA)",
                    "Modern ML (Cellpose-SAM ViT)",
                ],
            )
            is_classic = engine.startswith("Classic")

            data_source = st.radio(
                "Data Source",
                ["Synthetic 1P Demo (Instant)", "Local Session Files"],
            )

            if data_source == "Local Session Files":
                paths_text = st.text_area(
                    "Session Paths (.isxd / .tif / .h5, one per line)",
                    value="data/day1.isxd\ndata/day2.isxd",
                    height=95,
                )

            else:
                st.caption("Generates a 2-session (600-frame) synthetic 1P miniscope movie.")

            c_acq1, c_acq2 = st.columns(2)
            fps_raw = c_acq1.number_input("Raw Frame Rate (Hz)", 1.0, 100.0, 20.0, step=1.0)
            pixel_size_um = c_acq2.number_input("Pixel Size (µm/px)", 0.1, 20.0, 1.0, step=0.1)

            # 1. Preprocessing
            with st.expander("1. Cropping, Binning & Spatial Bandpass", expanded=True):
                enable_crop = st.checkbox("Enable Border Cropping", value=False)
                if enable_crop:
                    cc1, cc2, cc3, cc4 = st.columns(4)
                    y_min = cc1.number_input("y_min", 0, 500, 20)
                    y_max = cc2.number_input("y_max (-px)", -500, 0, -20)
                    x_min = cc3.number_input("x_min", 0, 500, 20)
                    x_max = cc4.number_input("x_max (-px)", -500, 0, -20)
                    crop_box = [int(y_min), int(y_max), int(x_min), int(x_max)]
                else:
                    crop_box = None

                spatial_ds = st.selectbox(
                    "Spatial Downsample Factor (Binning)",
                    options=[1, 2, 4, 8],
                    index=2 if (is_classic and data_source != "Synthetic 1P Demo (Instant)") else 0,
                )

                bp_enabled = st.checkbox(
                    "Enable 2D FFT Gaussian Spatial Bandpass Filter",
                    value=is_classic,
                )
                bp1, bp2 = st.columns(2)
                low_freq_px = bp1.number_input(
                    "Low Cutoff (pixel⁻¹)",
                    min_value=0.0001,
                    max_value=0.2,
                    value=0.005,
                    format="%.4f",
                    disabled=not bp_enabled,
                )
                high_freq_px = bp2.number_input(
                    "High Cutoff (pixel⁻¹)",
                    min_value=0.05,
                    max_value=1.0,
                    value=0.5,
                    format="%.2f",
                    disabled=not bp_enabled,
                )

            # 2. Motion Correction & QC
            with st.expander("2. Multi-Day Motion Correction (NoRMCorre) & QC", expanded=False):
                mc1, mc2 = st.columns(2)
                mc_rounds = mc1.number_input("Correction Rounds", 1, 10, 3)
                ref_frame_idx = mc2.number_input("Reference Frame Index", 0, 10000, 0)

                pw_rigid = st.checkbox("Piecewise-Rigid Correction (pw_rigid)", value=True)

                mc3, mc4, mc5 = st.columns(3)
                max_shift_px = mc3.number_input("Max Shift (px)", 1, 100, 10)
                stride_px = mc4.number_input("Patch Stride (px)", 16, 512, 120)
                overlap_px = mc5.number_input("Patch Overlap (px)", 4, 256, 25)

                mc6, mc7, mc8 = st.columns(3)
                frames_split = mc6.number_input("Frames / Split", 10, 1000, 150)
                max_dev_rigid = mc7.number_input("Max Deviation (px)", 1, 50, 5)
                decay_time_s = mc8.number_input("Decay Time τ (s)", 0.05, 5.0, 0.4, step=0.05)

                max_disloc_um = st.number_input(
                    "Max Cross-Day Dislocation QC Threshold (µm)",
                    min_value=0.5,
                    max_value=50.0,
                    value=5.0,
                    step=0.5,
                )

            # 3. Cell Extraction
            with st.expander("3. Cell Extraction (PCA-ICA vs. ViT)", expanded=True):
                if is_classic:
                    ex1, ex2, ex3 = st.columns(3)
                    ds_hz = ex1.number_input("ICA Target Rate (Hz)", 1.0, 30.0, 5.0, step=1.0)
                    n_pcs = ex2.number_input(
                        "PCA Components",
                        10,
                        2000,
                        500 if data_source != "Synthetic 1P Demo (Instant)" else 120,
                    )
                    n_ics = ex3.number_input(
                        "ICA Components",
                        5,
                        1000,
                        300 if data_source != "Synthetic 1P Demo (Instant)" else 60,
                    )

                    ex4, ex5 = st.columns(2)
                    min_area_px = ex4.number_input("Min Soma Area (px)", 3, 500, 15)
                    max_area_px = ex5.number_input("Max Soma Area (px)", 20, 5000, 400)
                    demix_overlapping = False
                else:
                    v1, v2 = st.columns(2)
                    vit_model = v1.selectbox("ViT Backbone", ["cpsam", "cpsam_v2", "cpdino"])
                    cell_diam_px = v2.number_input("Expected Cell Diameter (px)", 4, 100, 18)

                    v3, v4 = st.columns(2)
                    flow_thresh = v3.slider("Flow Threshold", 0.0, 1.0, 0.4, 0.05)
                    cellprob_thresh = v4.slider("Cell Prob Threshold", -6.0, 6.0, 0.0, 0.5)
                    demix_overlapping = st.checkbox(
                        "Ridge-Demix Overlapping 1P Masks", value=True
                    )

            # 4. Trace Extraction
            with st.expander("4. Full-Rate Trace Extraction", expanded=False):
                baseline_pct = st.slider(
                    "Baseline Percentile (F₀) for ΔF/F",
                    min_value=1,
                    max_value=50,
                    value=8,
                )

            run_config = {
                "experiment": {
                    "mode": "classic" if is_classic else "modern_vit",
                    "fps_raw": float(fps_raw),
                    "pixel_size_um": float(pixel_size_um),
                },
                "preprocessing": {
                    "crop": crop_box,
                    "spatial_downsample": int(spatial_ds),
                    "bandpass": {
                        "enabled": bool(bp_enabled),
                        "low_freq_px": float(low_freq_px),
                        "high_freq_px": float(high_freq_px),
                    },
                },
                "motion_correction": {
                    "rounds": int(mc_rounds),
                    "reference_frame_idx": int(ref_frame_idx),
                    "pw_rigid": bool(pw_rigid),
                    "max_shifts": [int(max_shift_px), int(max_shift_px)],
                    "strides": [int(stride_px), int(stride_px)],
                    "overlaps": [int(overlap_px), int(overlap_px)],
                    "num_frames_split": int(frames_split),
                    "max_deviation_rigid": int(max_dev_rigid),
                    "decay_time": float(decay_time_s),
                    "max_allowed_dislocation_um": float(max_disloc_um),
                },
                "extraction": (
                    {
                        "downsample_hz": float(ds_hz),
                        "n_pcs": int(n_pcs),
                        "n_ics": int(n_ics),
                        "min_area_px": int(min_area_px),
                        "max_area_px": int(max_area_px),
                    }
                    if is_classic
                    else {
                        "vit_model": vit_model,
                        "cell_diameter_px": float(cell_diam_px),
                        "flow_threshold": float(flow_thresh),
                        "cellprob_threshold": float(cellprob_thresh),
                        "demix_overlapping": bool(demix_overlapping),
                    }
                ),
                "traces": {
                    "target_hz": float(fps_raw),
                    "baseline_percentile": float(baseline_pct),
                },
            }

            b1, b2 = st.columns([2, 1])
            run_btn = b1.button("Run Pipeline", type="primary", width='stretch')
            b2.download_button(
                "Save YAML",
                data=yaml.safe_dump(run_config, sort_keys=False),
                file_name="soma2trace_config.yaml",
                mime="text/yaml",
                width='stretch',
            )

        with col_main:
            if run_btn:
                with st.status("Running soma2trace pipeline...", expanded=True) as status:
                    if data_source == "Synthetic 1P Demo (Instant)":
                        st.write("Generating 600-frame synthetic 1P movie with drift & neuropil...")
                        mov, _ = generate_synthetic_1p_movie(
                            n_frames=600, n_neurons=25, fps=float(fps_raw)
                        )
                        raw_sessions = [mov[:300], mov[300:]]
                    else:
                        paths = [p.strip() for p in paths_text.splitlines() if p.strip()]
                        if not paths:
                            st.error("Please select or paste at least one session file path.")
                            st.stop()
                        st.write(f"Loading {len(paths)} local sessions...")
                        raw_sessions = [load_movie(p) for p in paths]

                    st.write("Step 1: Cropping, spatial downsampling & bandpass filtering...")
                    preproc_sessions = [
                        run_preprocessing(m, run_config["preprocessing"]) for m in raw_sessions
                    ]

                    st.write(
                        f"Step 2: Running {mc_rounds}-round piecewise-rigid motion correction..."
                    )
                    mov_full, qc = motion_correct_multiday(
                        preproc_sessions,
                        run_config["motion_correction"],
                        pixel_size_um=float(pixel_size_um),
                        work_dir=".soma2trace_tmp",
                    )
                    st.json(qc)

                    if is_classic:
                        st.write(
                            f"Step 3: Downsampling to {ds_hz} Hz ΔF/F & running PCA-ICA "
                            f"({n_pcs} PCs → {n_ics} ICs)..."
                        )
                        ext = extract_pca_ica(
                            mov_full,
                            fps_raw=float(fps_raw),
                            cfg=run_config["extraction"],
                        )
                    else:
                        try:
                            st.write(
                                f"Step 3: Segmenting summary maps with {vit_model} Vision Transformer..."
                            )
                            ext = extract_vit_cellpose_sam(
                                mov_full, cfg=run_config["extraction"]
                            )
                        except ImportError as exc:
                            st.error(
                                f"{exc} — Switch to Classic mode or install `cellpose`."
                            )
                            st.stop()

                    st.write(
                        f"Step 4: Projecting {ext['masks'].shape[0]} spatial masks onto "
                        f"{fps_raw} Hz movie..."
                    )
                    f_raw, dff = extract_20hz_traces(
                        mov_full,
                        ext["masks"],
                        demix_overlapping=bool(demix_overlapping),
                        baseline_percentile=float(baseline_pct),
                    )

                    st.session_state["results"] = {
                        "masks": ext["masks"],
                        "max_proj": ext["max_proj"],
                        "f_raw": f_raw,
                        "dff": dff,
                        "fps_raw": float(fps_raw),
                        "accepted": [True] * ext["masks"].shape[0],
                    }
                    status.update(
                        label=f"Complete! Extracted {ext['masks'].shape[0]} candidate ROIs.",
                        state="complete",
                    )
            else:
                st.info(
                    "Select **Local Session Files** or "
                    "**Synthetic 1P Demo**, adjust your parameters on the left, and click **Run Pipeline**."
                )

    # ---------------------------------------------------------------------
    # TAB 2: INTERACTIVE MAX-PROJECTION OVERLAY & CURATION
    # ---------------------------------------------------------------------
    with tab_curate:
        if "results" not in st.session_state:
            st.info("Run the pipeline in Tab 1 first to inspect and curate candidate ROIs.")
        else:
            res = st.session_state["results"]
            masks = res["masks"]
            n_rois = masks.shape[0]
            fps_out = res["fps_raw"]

            if n_rois == 0:
                st.warning("No candidate ROIs passed spatial size thresholds.")
            else:
                roi_idx = st.slider("Inspect Candidate ROI #", 0, n_rois - 1, 0)
                c1, c2 = st.columns([1, 1])

                with c1:
                    keep = st.checkbox(
                        f"Accept ROI #{roi_idx} as True Neuron",
                        value=res["accepted"][roi_idx],
                        key=f"keep_{roi_idx}",
                    )
                    res["accepted"][roi_idx] = keep

                    fig_map = go.Figure()
                    fig_map.add_trace(
                        go.Heatmap(z=res["max_proj"], colorscale="Gray", showscale=False)
                    )
                    fig_map.add_trace(
                        go.Contour(
                            z=(masks[roi_idx] > 0).astype(float),
                            showscale=False,
                            contours=dict(start=0.5, end=0.5, coloring="lines"),
                            line=dict(color="lime" if keep else "red", width=2),
                        )
                    )
                    fig_map.update_layout(
                        title="Max-Intensity Projection + ROI Overlay",
                        yaxis=dict(autorange="reversed", scaleanchor="x"),
                        height=450,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_map, width='stretch')

                with c2:
                    time_s = np.arange(res["dff"].shape[1]) / fps_out
                    fig_tr = go.Figure()
                    fig_tr.add_trace(
                        go.Scatter(
                            x=time_s,
                            y=res["dff"][roi_idx],
                            mode="lines",
                            line=dict(color="#00CC96" if keep else "#EF553B", width=1.5),
                        )
                    )
                    fig_tr.update_layout(
                        title=f"{fps_out:.0f} Hz ΔF/F Trace — ROI #{roi_idx}",
                        xaxis_title="Time (s)",
                        yaxis_title="ΔF/F",
                        height=450,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_tr, width='stretch')

                n_kept = sum(res["accepted"])
                st.metric("Curated Neurons Retained", f"{n_kept} / {n_rois}")

                if st.button("Export Curated Full-Rate Traces (.h5)"):
                    keep_idx = [i for i, flag in enumerate(res["accepted"]) if flag]
                    save_h5(
                        "results/curated_neurons.h5",
                        {
                            "masks": masks[keep_idx],
                            "f_raw": res["f_raw"][keep_idx],
                            "dff": res["dff"][keep_idx],
                        },
                    )
                    st.success("Saved curated neurons to results/curated_neurons.h5")


if __name__ == "__main__":
    render_app()