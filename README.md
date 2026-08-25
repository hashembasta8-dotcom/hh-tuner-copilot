# 🔧 HH Tuner Copilot

**Mopar-First Tuning Assistant for HP Tuners**

A comprehensive datalog analysis tool that reduces manual work for reviewing datalogs, finding WOT pulls, comparing revisions, calculating fueling corrections, and detecting dangerous conditions.

---

## Features

- **HPT CSV Import** — Automatic channel mapping for 100+ HPT scanner channel names
- **WOT Pull Detection** — Auto-detects wide open throttle pulls with Mopar 86% threshold
- **Fuel Correction Engine** — Lambda error calculation with RPM/load histogram and wideband delay compensation
- **Bank-to-Bank Analysis** — Detects persistent lean conditions preventing incorrect global corrections
- **Fuel System Analyzer** — Tiered warnings for injector duty, fuel pressure, low-side pressure
- **Knock Analysis** — Classifies events as Isolated/Repeatable/Heat-Related/Gear-Dependent/Cylinder-Specific
- **Boost/Throttle Analyzer** — Detects belt slip, bypass opening, throttle intervention
- **ZF8 Transmission Analyzer** — Shift detection, quality analysis, slip detection, optimal shift RPM
- **Acceleration Calculator** — 60-130, 100-200 km/h, with revision comparison
- **Safety System** — STOP PULL conditions with rules engine
- **Vehicle Database** — SQLite storage for customers, vehicles, builds, revisions
- **Mopar Knowledge Packs** — Engine presets for 5.7/6.1/6.4/6.2 Hellcat/3.6 Pentastar

## Supported Platforms

- 5.7 Eagle / 5.7 Pre-Eagle / 6.1 HEMI
- 6.4 Apache / 6.4 BGE
- 6.2 Hellcat / 6.2 Redeye / 6.2 TRX
- 3.6 Pentastar Gen 1 / Gen 2
- ZF8 (8HP70/75/90) / NAG1 (W5A580)

## Tech Stack

- **Backend**: Python 3.11+ / Pandas / NumPy / SciPy
- **Dashboard**: Streamlit + Plotly
- **Database**: SQLite
- **Testing**: pytest (80 tests)

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

### Streamlit Cloud
1. Push to GitHub
2. Go to share.streamlit.io
3. New App → Select repo → `app.py` → Deploy

### Docker
```bash
docker build -t hh-tuner-copilot .
docker run -p 8501:8501 hh-tuner-copilot
```

## Design Philosophy

> **Measure → Calculate → Compare → Diagnose → Recommend**

The application assists the tuner, not automatically flashes vehicles. The AI handles explanation, prioritization, and conversation. The tuner remains responsible for calibration decisions.

---

*Built for Mopar tuners who want to understand what their logs are telling them.*
