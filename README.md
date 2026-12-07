# Micro-market Segmentation of Tiendas de Abarrotes (ZMVM)

Unsupervised clustering of **113,157 independent tiendas de abarrotes** (small, family-run corner grocery stores) in the Mexico City metro area (ZMVM), based on the micro-market around each store: nearby competition, access to supermarkets, and who lives there. The project uses **public data only**.

Capstone project · Postgraduate Diploma in Data Science & AI · Naomi Becker · December 2026

---

## Results at a glance

**Final model:** K-Means with **k = 4**, on 13 standardized features.

| Segment | Stores | Share | Typical store (medians) |
|---|---:|---:|---|
| 0 · Busy mixed-income commercial streets | 40,538 | 35.8% | 77 tiendas and 3 chain stores within 500 m; supermarket 860 m away |
| 1 · Underserved peripheral areas | 19,084 | 16.9% | 24 tiendas nearby, no chains; supermarket 2.6 km away |
| 2 · Established middle-class neighbourhoods | 17,381 | 15.4% | 12 years of schooling; 55% of homes own a car; supermarket 670 m away |
| 3 · Dense popular neighbourhoods, newer stores | 36,154 | 32.0% | 75 tiendas nearby; 9.3 years of schooling; 36% of stores first listed in 2024 |

| Check | Target | Result |
|---|---|---|
| Clustering tendency (Hopkins) | > 0.5 | 0.93 |
| Silhouette (k = 4) | ≥ 0.25 hoped | 0.126 (below target: stores form one continuous cloud) |
| Smallest segment | ≥ 5% | 15.4% |
| Bootstrap stability (mean ARI, 20 runs) | ≥ 0.80 | 0.934 |
| Surrogate Random Forest accuracy (explainability) | ≥ 90% | 94.9% |
| Disparate impact (fairness) | 0.8–1.25 | Depends on the policy: 0.15 / 4.81 / 1.53 for the three example policies tested |

**Models compared:** K-Means (k = 2–10, on scaled features and on 8 PCA components), hierarchical clustering (ward, average, complete) and DBSCAN (8 settings). K-Means at k = 3 scored best, but we chose k = 4 because it reveals a fast-growing segment, and it is still stable. DBSCAN put almost all stores in one cluster; it was used only to spot outliers (for example, the Central de Abasto).

**Fairness:** the CONAPO marginalization index was never a model input, but schooling, car ownership and household size act as proxies for it. Using segments to decide *whether* to serve a store would exclude marginalized areas. The report recommends using them to decide *how* to serve each store, and checking disparate impact every quarter.

Full write-up: [`reports/final_report.pdf`](reports/final_report.pdf) · Decks: [`reports/presentations/`](reports/presentations/) · Interactive map: [`reports/segments_map.html`](reports/segments_map.html)

---

## Data sources (all public)

You need data for three states: **09 Ciudad de México**, **15 Estado de México** and **13 Hidalgo**.

| Source | What we use | How to download | Save to |
|---|---|---|---|
| INEGI DENUE, May 2026 edition | Location and activity code (SCIAN) of every food retailer | https://www.inegi.org.mx/app/descarga/ → **DENUE** → edition **05/2026** → by state → **CSV** (the 3 states) | `data/raw/denue/` |
| INEGI Population and Housing Census 2020 | Resident variables by neighbourhood block (AGEB) | https://www.inegi.org.mx/programas/ccpv/2020/ → **Datos abiertos** → *Principales resultados por AGEB y manzana urbana* → **CSV** (the 3 states) | `data/raw/census/` |
| CONAPO Marginalization Index 2020 | Marginalization by urban AGEB (`IM_2020`, `GM_2020`), used only for the fairness audit | https://www.gob.mx/conapo/documentos/indices-de-marginacion-2020-284372 → section **Índice de marginación urbana 2020** → **"Base de datos a nivel AGEB 2020"** (not the R program) | `data/raw/conapo/` |

Raw data is **not** committed (it is too large). Notebook `01_load_data` filters each source (food retail SCIAN codes, AGEB-level Census rows, the three states) and lists the exact file names it expects; if a folder name there differs from the table, follow the notebook. The study area (2020 official metro-area municipalities) is set in `config.yaml`.

---

## Repository structure

```
├── config.yaml              # all settings: region, radius, features, model parameters, segment names
├── requirements.txt
├── data/
│   ├── raw/                 # downloaded sources (not committed)
│   ├── interim/             # filtered DENUE, Census and CONAPO tables (not committed)
│   └── processed/           # stores_features.parquet, segments_final.parquet (not committed)
├── notebooks/
│   ├── 01_load_data.ipynb
│   ├── 02_data_overview.ipynb
│   ├── 03_features.ipynb
│   ├── 04_eda_selection.ipynb
│   ├── 05_kmeans_hierarchical.ipynb
│   ├── 06_dbscan_stability.ipynb
│   ├── 07_explainability.ipynb
│   ├── 08_fairness.ipynb
│   └── 09_maps.ipynb
├── src/
│   └── models/tune_kmeans_hierarchical.py   # K-Means and hierarchical tuning
├── models/                  # scaler, PCA, final K-Means (k = 4), surrogate Random Forest
└── reports/                 # tuning tables, stability, personas, SHAP, fairness, figures, map, report, decks
```

---

## How to run

1. Create the environment (Windows, Anaconda Prompt):
   ```
   conda create -n capstone python=3.11
   conda activate capstone
   pip install -r requirements.txt
   ```
2. Download the three sources into `data/raw/` (see above).
3. Run the notebooks **in order**, 01 to 09. Between 04 and 05, run the tuning script from the repo root:
   ```
   python src/models/tune_kmeans_hierarchical.py
   ```
   Notebook 05 reads its outputs.
4. Results land in `models/` and `reports/`. Every random step uses `random_state = 42`.

---

## Limitations

- Low silhouette: segments have soft borders, and many stores sit between two groups.
- Census data is from 2020 and measured per neighbourhood (AGEB), not per store.
- No sales data was used, so the business value is a hypothesis to test in a pilot.
- The 500 m radius, the feature set and the Low/Medium/High marginalization grouping are design choices.

## Future work

- Track tienda openings and closures between DENUE editions (churn).
- Add traffic generators (schools, markets, transit stations) as features.
- Join company sales data in a pilot to measure the value of segment-based service.

---

## Use of Generative AI

Generative AI tools were used as a study assistant: to plan the work, explain methods, help debug errors and improve the clarity of the writing. All code was run, and all results were checked, by the author.

## License

Data belongs to INEGI and CONAPO under their own terms of use.
