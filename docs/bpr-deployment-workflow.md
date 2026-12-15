# CineMind — BPR Model Deployment & Rollback Runbook

This runbook documents the manual, auditable workflow for deploying, registering, activating, rolling back, and disabling trained MovieLens 25M BPR artifact bundles in CineMind.

## 1. Immutable Artifact Layout

Production artifact root:
- Windows: `D:\CineMind\ml\data\artifacts`
- Contains versioned subdirectories treated as immutable once exported:
  - `bpr-ml25m-v1.0.0/` (rollback baseline; `7,366`-term MovieLens TF-IDF vocabulary)
  - `bpr-ml25m-v1.1.0/` (recommended candidate; `25,000`-term TMDB-enriched TF-IDF vocabulary)

Each bundle directory contains 4 verified files:
- `manifest.json` (`schemaVersion: 1`, `format: "cinemind_ml_bundle_v1"`)
- `item_factors.bin` (`51,203 * 65 * 4 = 13,312,780` bytes, `float32_le`, `embeddingDim: 64`)
- `item_index.json` (`51,203` unique MovieLens-to-TMDB entries, `1,911,175` bytes)
- `tfidf_vocab.json` (`versionTag`-matched vocabulary, `cinemind-tok-v1`)

Never overwrite an existing version directory in place. New releases must introduce a new `versionTag` directory.

---

## 2. Verified Registry Metadata

### `bpr-ml25m-v1.0.0` (Rollback Candidate)
- `version_tag`: `bpr-ml25m-v1.0.0`
- `algorithm`: `bpr_mf`
- `framework`: `pytorch_bpr_mf`
- `embedding_dim`: `64`
- `item_count`: `51203`
- `training_sources`: `["movielens_25m"]`
- `metrics`: `{"ndcgAt10": 0.07521, "hitRateAt10": 0.3251, "catalogCoverage": 0.062106}`
- Initial `is_active`: `false`

### `bpr-ml25m-v1.1.0` (Production Candidate)
- `version_tag`: `bpr-ml25m-v1.1.0`
- `algorithm`: `bpr_mf`
- `framework`: `pytorch_bpr_mf`
- `embedding_dim`: `64`
- `item_count`: `51203`
- `training_sources`: `["movielens_25m", "tmdb_metadata"]`
- `metrics`: `{"ndcgAt10": 0.07521, "hitRateAt10": 0.3251, "catalogCoverage": 0.062106}`
- Initial `is_active`: `false`

SHA-256 digests are stored inside each bundle's `manifest.json` and verified at load time by `loadMlArtifactBundle()` in `lib/ml/artifacts.ts`.

---

## 3. Administration CLI Security Rules

CLI entrypoint: `scripts/ml-admin.mjs` (backed by server-only `lib/ml/registry-workflow.ts`).
- Requires Node.js with `--conditions=react-server` so `server-only` guards pass strictly in offline/admin CLI execution.
- Reads `SUPABASE_SERVICE_ROLE_KEY` exclusively from `process.env`. Never pass keys or tokens as CLI arguments.
- Never runs automatically during `next build`, `next dev`, or `next start`.

---

## 4. Standard Deployment Sequence (When Authorized)

1. **Validate local bundles (offline, zero DB writes)**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs validate --version bpr-ml25m-v1.0.0 --artifacts-dir D:\CineMind\ml\data\artifacts
   node --conditions=react-server scripts/ml-admin.mjs validate --version bpr-ml25m-v1.1.0 --artifacts-dir D:\CineMind\ml\data\artifacts
   ```

2. **Configure server environment (`ML_ARTIFACTS_DIR` + temporary `SUPABASE_SERVICE_ROLE_KEY`)**
   - Set `ML_ARTIFACTS_DIR=D:\CineMind\ml\data\artifacts` in `.env.local` (or server environment).
   - Export `SUPABASE_SERVICE_ROLE_KEY` in the operator shell only for administrative commands.

3. **Dry-run registration check**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs dry-run --version bpr-ml25m-v1.1.0
   ```

4. **Register models as inactive (`is_active = false`)**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs register --version bpr-ml25m-v1.0.0
   node --conditions=react-server scripts/ml-admin.mjs register --version bpr-ml25m-v1.1.0
   ```

5. **Inspect registry status before activation**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs status
   ```

6. **Activate target version atomically via `activate_model_version` RPC**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs activate --version bpr-ml25m-v1.1.0
   ```

7. **Verify active version & restart Next.js server**
   ```powershell
   node --conditions=react-server scripts/ml-admin.mjs status
   ```

---

## 5. Rollback & Emergency Content-Only Fallback

- **Atomic rollback to `bpr-ml25m-v1.0.0`** (preserves single-active constraint inside PostgreSQL transaction):
  ```powershell
  node --conditions=react-server scripts/ml-admin.mjs rollback --version bpr-ml25m-v1.0.0
  ```
- **Disable BPR collaborative inference completely (return to content-based / cold-start)**:
  ```powershell
  node --conditions=react-server scripts/ml-admin.mjs deactivate
  ```
  Alternatively, unset `ML_ARTIFACTS_DIR` and restart Next.js; `loadActiveMlArtifactBundle()` returns `ARTIFACTS_DIR_NOT_CONFIGURED` and recommendations fall back cleanly to content-based and Bayesian cold-start scoring.
