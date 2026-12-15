# CineMind Offline ML Workspace (`ml/`)

Isolated Python data preparation workspace for CineMind (Task 3.3.5). Completely independent from the Next.js application runtime and build.

## Environment Setup

```powershell
# From D:\CineMind\ml
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: setuptools wheel numpy pandas pyyaml pytest
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
```

## MovieLens 25M Dataset (Manual Download Required)

- **Official Source**: `https://files.grouplens.org/datasets/movielens/ml-25m.zip`
- **Archive Size**: ~250 MB zip
- **Disk Requirement**: ~1.2 GB+ extracted (`ratings.csv`, `movies.csv`, `tags.csv`, `links.csv`) plus ~500 MB for processed outputs.

Print download instructions anytime:
```powershell
.\.venv\Scripts\python.exe scripts\download_movielens_info.py
```

## Running Data Preparation

1. Copy `config/prep.example.yaml` to `config/prep.local.yaml` and set `raw_dir` (and optional `tmdb_metadata_path`).
2. Run:
   ```powershell
   .\.venv\Scripts\python.exe -m cinemind_ml.cli --config config\prep.local.yaml
   ```

Outputs are written to `data/interim/`, `data/processed/`, and `data/reports/`.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```
