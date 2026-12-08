# GeoNexus AI — Architecture, Presentation Outline & Viva Q&A

## 1. System Architecture Explanation

GeoNexus AI follows a **four-layer modular architecture** designed for scientific traceability, strict separation of data stages, and interactive 3D visual analytics:

1. **Ingestion & Provenance Layer (`src/data_loader.py`, `utils/config.py`)**
   - Supports four ingestion paths: NASA FIRMS Area CSV API (`FIRMS_MAP_KEY` via environment variable), NASA FIRMS public 24h global feeds (`MODIS_24H`, `VIIRS_SNPP_24H`, `VIIRS_NOAA20_24H`), local/uploaded CSV files, and a clearly labelled synthetic sample dataset (`data/sample/sample_thermal_observations.csv`).
   - Attaches a `DatasetMetadata` record (`source_name`, `source_type`, `is_real_nasa_data`, `retrieved_at_utc`, `from_cache`, `disclaimer`) so every dashboard view displays data provenance honestly.
   - Caches raw downloads in `data/raw/` with `.meta.json` sidecars and implements retry-with-backoff for HTTP `429` and transient `5xx` responses.

2. **Validation & Normalization Layer (`src/data_validator.py`, `src/data_cleaner.py`, `utils/helpers.py`)**
   - Unifies MODIS (`brightness`, numeric confidence `0–100`) and VIIRS (`bright_ti4`, categorical `l`/`n`/`h`) schemas into canonical columns (`brightness`, `bright_t31`, `confidence_numeric`, `confidence_level`, `acq_datetime`, `region`).
   - Rejects invalid coordinates outside `[-90, 90]` / `[-180, 180]`, converts negative FRP to `NaN` prior to audited median imputation, and deduplicates spatio-temporal satellite overlaps.

3. **AI & Analytical Layer (`src/hotspot_clustering.py`, `src/anomaly_detector.py`, `src/analytics.py`)**
   - **DBSCAN Spatial Clustering:** Converts `(latitude, longitude)` degrees to radians and computes exact great-circle neighborhoods using `metric="haversine"` with `eps_rad = eps_km / 6371.0088`. Clusters dense regions (`cluster_id >= 0`) and flags isolated points as noise (`cluster_id == -1`).
   - **Isolation Forest Anomaly Detection:** Standardizes non-leaky numeric thermal features (`brightness`, `frp`, `confidence_numeric`, `bright_t31`) via median imputation and `StandardScaler`, fits `IsolationForest`, and computes observation-level explanations via median-perturbation score sensitivity and standardized z-scores (`±σ`).
   - **Aggregations:** Computes dataset-driven `GlobalKPIs`, regional/satellite/daily summaries, and display categories.

4. **Interactive 3D Mission-Control Presentation Layer (`app.py`, `dashboard/`)**
   - Renders a dark space-themed 5-page Streamlit interface centered around a rotatable/zoomable Plotly orthographic 3D Earth globe (`dashboard/globe_viz.py`).

---

## 2. Final-Year Project Presentation Outline (12 Slides)

1. **Title Slide:** GeoNexus AI — Intelligent Satellite-Based Earth Monitoring and Anomaly Detection System.
2. **Problem Statement & Motivation:** Volume of daily global satellite thermal detections (MODIS/VIIRS) and the need to separate spatial clusters from multi-feature statistical anomalies with explainable visualization.
3. **Core Objectives & Scope:** End-to-end NASA FIRMS ingestion, Haversine DBSCAN clustering, explainable Isolation Forest, 3D Earth visualization, and scientific integrity (non-predictive prototype).
4. **Satellite Data Engineering (NASA FIRMS):** MODIS (~1 km) vs. VIIRS (~375 m) characteristics, schema harmonization, coordinate validation, deduplication, and caching.
5. **System Architecture:** 4-layer modular Python design (`data/raw`, `data/processed`, `data/sample`, `src/`, `dashboard/`, `utils/`, `tests/`).
6. **AI Method 1 — Spatial Hotspot Clustering (DBSCAN):** Why Euclidean distance fails on lat/lon, Haversine radian conversion, `eps_km` & `min_samples` tuning, and noise separation.
7. **AI Method 2 — Anomaly Detection (Isolation Forest):** Feature scaling, configurable contamination, leakage prevention, and why unsupervised models do not invent precision/recall without ground truth.
8. **Observation-Level Explainability:** Median-perturbation score sensitivity + z-score attribution (`±σ`) explaining *why* a hotspot was flagged.
9. **3D Earth Visualization & UI/UX Design:** NASA mission-control dark aesthetic, orthographic 3D globe, Orange/Red/Purple/Blue display encoding, and region focus presets.
10. **Live System Demonstration (5 Pages):** Global Overview, 3D Earth Explorer, AI Intelligence, Regional Analytics, Data Center.
11. **Verification & Testing:** `pytest` suite (19 automated unit & smoke tests) plus live verification on 6,904 NASA FIRMS MODIS 24h global observations.
12. **Limitations, Scientific Integrity & Future Work:** Thermal anomaly vs. confirmed fire distinction, proposed research contribution (integrated spatial clustering + explainable anomaly workflow), and future integration with weather/land-cover datasets.

---

## 3. Viva Questions & Answers

**Q1: Why did you use Haversine distance instead of Euclidean distance in DBSCAN?**  
*Answer:* Latitude and longitude lie on an approximately spherical Earth, where 1 degree of longitude shrinks from ~111.32 km at the equator to 0 km at the poles. Euclidean distance on raw degrees distorts geographic proximity at higher latitudes. Converting coordinates to radians and using `metric="haversine"` with `eps_km / 6371.0088` measures true great-circle surface distance in kilometers.

**Q2: Does a dense DBSCAN spatial cluster mean a severe wildfire?**  
*Answer:* No. DBSCAN measures spatial density of thermal detections within `eps_km`—it does not confirm fire severity or even whether a detection is a wildfire. Multiple detections from industrial complexes, agricultural burns, or overlapping satellite passes can also form dense clusters.

**Q3: Why did you choose Isolation Forest for anomaly detection, and why are accuracy/F1 scores not reported?**  
*Answer:* NASA FIRMS observations are unlabeled with respect to ground-truth anomalies or fire confirmation. Isolation Forest is an unsupervised tree-based isolation algorithm that scales efficiently to thousands of multi-dimensional thermal records without requiring labeled training data. Reporting accuracy, precision, recall, or F1 without verified ground-truth labels would require fabricating labels, which violates scientific integrity.

**Q4: How does GeoNexus AI explain why an observation was flagged as an anomaly?**  
*Answer:* For each observation, the system evaluates both standardized z-scores (`±σ` from the dataset mean) and **median-perturbation sensitivity**—measuring how much the Isolation Forest `decision_function` shifts toward normality when each input feature (`brightness`, `frp`, `confidence_numeric`, `bright_t31`) is replaced by the dataset median. The top driving variables and percentage shares are presented in the UI.

**Q5: How do MODIS and VIIRS observations differ in your data-cleaning pipeline?**  
*Answer:* MODIS (`Terra`/`Aqua`, ~1 km resolution) reports brightness in `brightness` and `bright_t31` with numeric confidence (`0–100`), whereas VIIRS (`Suomi-NPP`/`NOAA-20`/`NOAA-21`, ~375 m resolution) uses `bright_ti4`/`bright_ti5` and categorical confidence (`l`, `n`, `h`). `src/data_cleaner.py` harmonizes column aliases and maps VIIRS categorical confidence deterministically alongside raw confidence preservation.

**Q6: How do you prevent target leakage in the Isolation Forest model?**  
*Answer:* Only intrinsic physical/sensor observation features (`brightness`, `frp`, `confidence_numeric`, `bright_t31`) are passed to `IsolationForest`. Spatial cluster assignments (`cluster_id`), display categories, and geographic region labels are excluded from anomaly model training.

**Q7: How does the application behave when NASA FIRMS API credentials or internet access are unavailable?**  
*Answer:* Credentials are read only from `FIRMS_MAP_KEY` environment variables (never hardcoded). Public 24h NASA FIRMS feeds work without a key when online and are cached in `data/raw/`. When offline or unconfigured, GeoNexus AI falls back to a clearly labelled synthetic sample dataset (`is_real_nasa_data=False`) and displays an explicit banner stating it is not live NASA telemetry.
