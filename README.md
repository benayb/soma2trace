# soma2trace

**1-Photon & 2-Photon Calcium Imaging Cell Curation Pipeline (`Classic` + `Modern ViT`)**

`soma2trace` is a pure-Python CLI and interactive GUI for cell curation and trace extraction from 1P or 2P microscopy recordings.

---

## Features

* **Unified I/O:** Natively ingests `.isxd`, `.tif`/`.tiff`, and `.h5` movies, plus a built-in synthetic 1P miniscope recording generator for testing.

* **Dual Extraction Approaches:**
  * **`classic` Mode (Reproducible Longitudinal 1P Pipeline):** Border cropping, spatial binning ($1\times\text{–}8\times$), 2D FFT Gaussian spatial bandpass filtering ($0.005\text{–}0.5\text{ pixel}^{-1}$), multi-day concatenation, multi-round piecewise-rigid NoRMCorre motion correction with automated cross-day dislocation QC ($< 5\ \mu\text{m}$), downsampled $\Delta F/F$ spatiotemporal PCA-ICA, and trace projection.
  * **`modern_vit` Mode (Deep Learning / Vision Transformer Pipeline):** Computes multi-feature summary projections (`Mean`, `Local Correlation`, `Peak-to-Noise Ratio`) and segments neurons via **Cellpose-SAM** (Vision Transformer backbone) with ridge-regularized demixing for overlapping 1P footprints.

* **Interactive Parameter Studio & ROI Curation (Streamlit):**
  * Configure every preprocessing, motion-correction, and extraction parameter directly in the browser—no manual YAML editing required.
  * Export your tuned UI settings with **Save YAML** for reproducible headless CLI batch runs.
  * Sort ROIs with an interactive Max-Intensity Projection overlay with $\Delta F/F$ trace viewer
  * Export curated cell traces into `.h5`.
---

## Quick Start

### 1. Clone & Install

```bash
git clone [https://github.com/](https://github.com/)<benayb>/soma2trace.git
cd soma2trace

# Setup the environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[all]"

# Optional pip extras:
pip install -e ".[classic]"   # CaImAn NoRMCorre
pip install -e ".[ml]"        # PyTorch + Cellpose-SAM (ViT)
pip install -e ".[inscopix]"  # .isxd reader
```

### 2. Launch the local GUI

```bash
# Option A: Open in your default browser
soma2trace ui

# Option B: Open in a desktop window
soma2trace desktop
```

Select "Synthetic 1P Demo (Instant)" in Tab 1 to test both extraction engines and inspect candidate cells in Tab 2 without needing external imaging files.

### 3. Run Headless Batch Processing via CLI

Edit configs/classic_1p.yaml or configs/modern_vit_1p.yaml with your session paths and run:

```bash
soma2trace run --config configs/classic_1p.yaml
```

Outputs are written to results/<experiment_name>/:
- motion_qc.json — Per-session cross-day residual dislocation ($\mu\text{m}$) and pass/fail flags.
- pipeline_results.h5 — Motion-corrected $20\text{ Hz}$ movie, spatial masks, max/mean projections, raw fluorescence, and $\Delta F/F$ traces.

### Repository Structure 

```text
soma2trace/
├── .gitignore                      # Ignores .venv/, __pycache__/, .soma2trace_tmp/, data/, results/, and large data (.isxd, .tif, .h5)
├── .streamlit/
│   └── config.toml                 # Dark mode theme configuration
├── app.py                          # Root Streamlit entrypoint (calls soma2trace.app.render_app())
├── configs/
│   ├── classic_1p.yaml             # Default Classic pipeline config (Bandpass + NoRMCorre + PCA-ICA)
│   └── modern_vit_1p.yaml          # Default Modern ML config (Cellpose-SAM ViT + ridge demixing)
├── LICENSE                         # MIT License
├── pyproject.toml                  # Package metadata, dependencies, extras ([classic,ml,desktop]), & CLI entrypoints
├── README.md                       # Project documentation, installation, CLI/UI guide, & citations
├── requirements.txt                # Core dependencies
├── src/
│   └── soma2trace/
│       ├── __init__.py             # Package version & exports
│       ├── app.py                  # Streamlit interactive parameter studio & ROI curation UI
│       ├── cli.py                  # CLI commands (`soma2trace run`, `soma2trace ui`, `soma2trace desktop`)
│       ├── config.py               # YAML configuration loader & validator
│       ├── desktop.py              # Standalone native desktop window launcher (PyQt6 webview / frameless browser fallback)
│       ├── extract_classic.py      # Downsampled ΔF/F + spatiotemporal PCA-ICA extraction
│       ├── extract_vit.py          # Summary feature maps + Cellpose-SAM ViT segmentation
│       ├── io.py                   # .isxd / .tif / .h5 I/O + built-in synthetic 1P movie generator
│       ├── motion.py               # Multi-day concatenation, multi-round NoRMCorre, & <5 µm dislocation QC
│       ├── preprocess.py           # Border cropping, spatial downsampling, & 2D FFT spatial bandpass filter
│       └── traces.py               # Full-rate fluorescence & ΔF/F trace projection (with 1P ridge demixing)
└── tests/
    └── test_pipeline.py            # End-to-end synthetic smoke test
```

### Methods & Citations

If you use soma2trace in your research, please cite the underlying foundational methods:

- **NoRMCorre:** Pnevmatikakis, E. A., & Giovannucci, A. (2017). NoRMCorre: An online algorithm for piecewise rigid motion correction of calcium imaging data. Journal of Neuroscience Methods, 291, 83–94.
- **CaImAn:** Giovannucci, A., et al. (2019). CaImAn an open source tool for scalable calcium imaging data analysis. eLife, 8, e38173.
- **Spatiotemporal PCA-ICA:** Mukamel, E. A., Nimmerjahn, A., & Schnitzer, M. J. (2009). Automated analysis of cellular signals from large-scale calcium imaging data. Neuron, 63(6), 747–760.
- **CIAtah:** Corder, G., et al. (2019). An amygdalar neural ensemble that encodes the unpleasantness of pain. Science, 363(6424), 276–281.Cellpose-SAM: Pachitariu, M., et al. (2025).
- **Cellpose-SAM:** Pachitariu, M., et al. (2025). Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv.