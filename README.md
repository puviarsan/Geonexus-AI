# GeoNexus AI — Intelligent Satellite-Based Earth Monitoring & Anomaly Detection System

GeoNexus AI is an AI-powered geospatial Earth observation platform built with Python, Streamlit, Plotly, and Scikit-learn. It ingests NASA FIRMS (Fire Information for Resource Management System) MODIS and VIIRS thermal anomaly observations, performs geographic Haversine DBSCAN clustering and explainable Isolation Forest anomaly detection, and presents global activity on an interactive 3D Earth globe.

> **Scientific Integrity Notice:** GeoNexus AI is an AI and Data Science research/analytics prototype—**not** an operational wildfire warning or prediction service. Satellite hotspots represent elevated infrared thermal signatures (which can include agricultural burning, industrial gas flares, volcanic activity, or solar glint) and **not** confirmed wildfires.

---

## Key Capabilities

- **NASA FIRMS Satellite Ingestion (`src/data_loader.py`):**
  - Default combined loader (`load_local_firms_datasets`) reads the three NASA FIRMS NRT CSV files from `data/raw/` (`fire_nrt_J1V-C2_862426.csv`, `fire_nrt_J2V-C2_862427.csv`, `fire_nrt_M-C61_862425.csv`), preserves `satellite_source`, and raises an explicit error if any file is missing rather than silently falling back to sample data.
  - Authenticated NASA FIRMS Area CSV API via `FIRMS_MAP_KEY` environment variable.
  - Publicly accessible 24-hour global NASA FIRMS CSV feeds (`VIIRS_SNPP_24H`, `VIIRS_NOAA20_24H`, `MODIS_24H`).
  - Local/uploaded CSV ingestion and an explicit offline sample dataset option (`data/sample/sample_thermal_observations.csv`).
  - Local disk caching (`data/raw/`) with UTC retrieval metadata, HTTP error handling, and exponential backoff on rate limits (`HTTP 429`).
- **Data Validation & Cleaning (`src/data_validator.py`, `src/data_cleaner.py`):**
  - Normalizes MODIS (`brightness`, numeric confidence `0–100`) and VIIRS (`bright_ti4`, categorical confidence `l`/`n`/`h`) schemas.
  - Validates geographic bounds (`latitude ∈ [-90, 90]`, `longitude ∈ [-180, 180]`), sanitizes negative FRP, parses UTC `acq_datetime`, deduplicates observations, and assigns macro-regions.
- **Spatial Hotspot Clustering — DBSCAN (`src/hotspot_clustering.py`):**
  - Uses `DBSCAN(metric="haversine", algorithm="ball_tree")` with coordinates converted to radians and `eps_km` scaled by Earth radius (`6371.0088 km`).
  - Separates dense spatial clusters (`cluster_id >= 0`) from isolated noise (`cluster_id == -1`).
- **Explainable Anomaly Detection — Isolation Forest (`src/anomaly_detector.py`):**
  - Unsupervised `IsolationForest` trained on scaled numeric observation variables (`brightness`, `frp`, `confidence_numeric`, `bright_t31`) with configurable `contamination` and zero target/cluster leakage.
  - Computes per-observation feature attribution using median-perturbation score sensitivity and standardized z-scores (`±σ`).
- **5-Page Mission-Control Dashboard (`app.py`, `dashboard/`):**
  1. **Global Overview:** Live KPIs, interactive 3D Earth centerpiece, regional summary, and provenance card.
  2. **3D Earth Explorer:** Rotatable/zoomable orthographic globe with region rotation presets, satellite/date/FRP/category filters, and DBSCAN centroid overlays.
  3. **AI Intelligence:** Cluster diagnostics, Isolation Forest score distribution, feature contribution rankings, row-level anomaly explanations, limitations, and CSV export.
  4. **Regional Analytics:** Regional comparisons, FRP box plots, daily temporal trends, satellite/instrument breakdowns, and 2D global map.
  5. **Data Center:** Custom CSV upload, raw vs. cleaned inspection, validation & missing-value audit, processed CSV export, and NASA FIRMS documentation.

---

## Project Architecture

```text
d:\geonexus\
├── app.py                        # Streamlit entry point, sidebar controls & caching
├── requirements.txt              # Python package dependencies
├── pytest.ini                    # Pytest configuration
├── .env.example                  # Template for FIRMS_MAP_KEY environment variable
├── data/
│   ├── raw/                      # Cached NASA FIRMS CSV & metadata JSON files
│   ├── processed/                # Exported cleaned/analyzed snapshots
│   └── sample/                   # Clearly labelled synthetic sample dataset
├── utils/
│   ├── config.py                 # Paths, FIRMS endpoints, canonical schema & aliases
│   └── helpers.py                # Timestamp, confidence, time & region utilities
├── src/
│   ├── data_loader.py            # Ingestion, API retries & local caching
│   ├── data_validator.py         # Schema & coordinate validation reports
│   ├── data_cleaner.py           # Normalization, deduplication & imputation
│   ├── hotspot_clustering.py     # Haversine DBSCAN clustering
│   ├── anomaly_detector.py       # Isolation Forest + perturbation/z-score explanations
│   └── analytics.py              # Global KPIs, aggregations & pipeline runner
├── dashboard/
│   ├── styles.py                 # Dark space CSS, KPI cards & provenance banner
│   ├── globe_viz.py              # Interactive 3D Plotly orthographic Earth & theme helpers
│   ├── overview.py               # Page 1 — Global Overview
│   ├── earth_explorer.py         # Page 2 — 3D Earth Explorer
│   ├── ai_intelligence.py        # Page 3 — AI Intelligence
│   ├── regional_analytics.py     # Page 4 — Regional Analytics
│   └── data_center.py            # Page 5 — Data Center
├── docs/
│   └── PROJECT_DEFENSE_GUIDE.md  # Architecture deep-dive, presentation outline & Viva Q&A
└── tests/
    ├── test_data_cleaning.py
    ├── test_clustering.py
    ├── test_anomaly_detection.py
    └── test_dashboard_smoke.py
```

---

## Local Setup & Execution

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Optional: Configure NASA FIRMS API Key
Public 24-hour NASA FIRMS global feeds work out-of-the-box without a key. For custom multi-day area queries via the authenticated FIRMS API, obtain a free `MAP_KEY` from [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/api/map_key/) and set it as an environment variable:
```powershell
$env:FIRMS_MAP_KEY="your_firms_map_key_here"
```

### 3. Run the Test Suite
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 4. Launch the Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Visual Encoding Legend

On the 3D Earth and global maps, marker colors represent **analytical display categories** (not verified ground events):
- **Orange (`#fb923c`):** Standard thermal observation
- **Red (`#ef4444`):** High-intensity thermal observation ($\ge$ 85th percentile FRP)
- **Purple (`#a855f7`):** Isolation Forest model-flagged statistical anomaly
- **Blue (`#38bdf8`):** DBSCAN spatial cluster centroid overlay

---

## References & Additional Documentation

- NASA FIRMS Portal: https://firms.modaps.eosdis.nasa.gov/
- NASA FIRMS API Docs: https://firms.modaps.eosdis.nasa.gov/api/
- Architecture, Presentation Outline & Viva Q&A: [docs/PROJECT_DEFENSE_GUIDE.md](docs/PROJECT_DEFENSE_GUIDE.md)
