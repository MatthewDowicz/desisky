# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Release-agnostic sky spectra extraction** for rebuilding the training set from a DESI spectro reduction on NERSC
  - `scripts/extract_sky_spectra.py` — per-exposure, focal-plane-averaged sky spectra from `--release` (loa, jura, ...) into monthly FITS files, parallel over months and resumable; replaces the `GetData.ipynb` extraction cells
  - `scripts/stack_sky_spectra.py` — stacks the monthly files into the `full_sky_spec_<release>.{npy,csv}` pair consumed by `prepare_training_data.py`, dropping exposures with no usable petal and adding `SKY_MAG_V_SPEC`
  - `jobs/extract_sky_spectra.sh` — SLURM wrapper: `sbatch jobs/extract_sky_spectra.sh [release] [nproc]`
- **Early stopping for LDM training** — `LDMTrainingConfig.patience` / `desisky-train-ldm --patience N` ends training once the gated validation loss has not improved for N epochs. `LDMTrainingHistory.stopped_early` records whether it fired and `patience` is written to the checkpoint's `training.config`. The NERSC LDM job scripts use `--patience 3000` (the loa runs found their best EMA model by epoch 2100-3300 of a 5k-25k budget; the dark run then spent 10 h past its minimum before the 12 h limit)
- **Broadband and VAE checkpoints record their validation split** — `TrainingConfig` gained `seed`, `val_split`, and `val_expids`, `VAETrainingConfig` gained `val_split` and `val_expids`; `desisky-train-broadband`, `desisky-train-vae`, and `scripts/nersc_train_vae.py` fill them in and write them to the checkpoint metadata (`training.val_expids`, same location as LDM checkpoints), so every model's held-out set can be rebuilt with `get_validation_mask`

- **Training on a fixed partition shared by all models** — `desisky-train-vae`, `desisky-train-ldm`, `desisky-train-broadband` and `scripts/nersc_train_vae.py` take `--split-manifest`, a CSV (as written by `scripts/split_loa_paper.py` for the dataset of `scripts/prepare_loa_paper.py`) that gives every exposure its row in the flux array, its night, the models it is eligible for and the partition of its night: train, validation or test
  - With a manifest no random split is drawn. Exposures are matched by EXPID, NIGHT and row are checked against the data, the model's eligibility flag is applied within the existing partition, and the run stops if anything disagrees. Validation exposures are used for checkpoint selection, early stopping and the training figures; the reserved test exposures are counted but never loaded, encoded or plotted
  - `desisky-train-ldm` uses the conditioning columns as stored, requires `--vae-path`, and refuses a VAE checkpoint that was not trained on the same manifest
  - Checkpoints gain a `provenance` header: dataset and manifest hashes, training and validation EXPIDs, git revision, seed, batch size and, for the LDM, the hash of the VAE checkpoint and the fitted statistics. `training.best_validation_epoch` is written by all trainers. Existing keys are unchanged, so earlier loading and inference code keeps working
  - New in `desisky.data`: `load_split_manifest`, `SplitManifest`, `SplitSelection`, `SplitManifestError` and `locate_by_expid`. `vae_loss_infovae` and `mmd_rbf_biased` accept per-row weights
  - Without `--split-manifest` the command lines behave as before

### Changed

- `scripts/nersc_train_vae.py` no longer trims the training and validation sets to a multiple of the batch size. The data are padded to whole batches and the padding rows have weight 0 in the reconstruction, KL and MMD terms, so every observation is used and the fixed batch shape needed on Perlmutter is kept. Epoch metrics are means over observations
- `BroadbandTrainer` averages the training and validation loss over observations instead of over batches, so an incomplete final batch no longer counts as much as a full one in checkpoint selection
- `jobs/train_{vae,ldm_dark,ldm_moon,ldm_twilight,broadband}.sh` train on `training_data/loa_paper_v1` with `training_data/loa_paper_splits_v2/split_manifest.csv` and write to `models/loa_paper_v1_splits_v2/`, refusing to replace an existing checkpoint. The LDM jobs no longer name a VAE checkpoint: `VAE_CHECKPOINT` must be passed to `sbatch`. Hyperparameters are unchanged; the LDM jobs pass `--patience 3000` and the dark job's time limit is 24 h

### Fixed

- **The InfoVAE loss drew its prior samples with the key of the reparameterization noise.** `vae_loss_infovae` passed the same key to the model and to the prior draw of the MMD term. Both draws have the shape of the latent, so the prior samples were the reparameterization noise itself, and the MMD term compared each latent `mean + std * noise` with its own `noise`. The key is now split: one key for the model, one for the prior samples. This changes the training of `VAETrainer`, `desisky-train-vae` and `scripts/nersc_train_vae.py`; a given seed no longer reproduces an earlier run
- **`desisky-train-ldm` computed `sigma_data` from the training and validation latents together.** It is now computed from the training latents only, like the conditioning means and standard deviations, with or without a split manifest. The validation EXPIDs are now written to the LDM checkpoint, as the documentation already stated
- **Metadata and spectra misaligned after solar flux enrichment** — `attach_solar_flux` sorted the metadata by observation time for its nearest-time merge and returned it in that order with a new index, while the flux array kept its original order. Every row that was not already in chronological order came back next to another exposure's spectrum.
  - Affected: `SkySpecVAC.load()` and the `load_dark_time()`, `load_sun_contaminated()` and `load_moon_contaminated()` subsets, `scripts/prepare_training_data.py`, `desisky-train-ldm` with a `.csv` or `.fits` `--data-path`, and any direct call to `attach_solar_flux` on metadata paired with spectra. `attach_solar_flux` has behaved this way since 0.1.0, and `SkySpecVAC` has called it on every load since 0.7.0. Input already in chronological order was not affected.
  - In the DR1 VAC (v1.0), 1,136 of 9,176 exposures were mislabelled (471 from June 2021 and 665 from February 2022). With the default `exclude_known_bad=True`, 955 of the 8,995 returned rows were mislabelled, and the 181 spectra from 4–12 June 2021 that the filter is meant to remove were kept under other exposures' metadata.
  - `attach_solar_flux` now returns the rows in the order it was given, with the original index (including non-consecutive and duplicate labels) and every other column unchanged, so metadata, conditioning and spectra stay paired through enrichment and the filters that follow. The matched `SOLFLUX` values, the 12 h default tolerance and NaN for unmatched rows are unchanged.
  - `attach_solar_flux` also no longer drops a metadata column named `datetime`, no longer fails when the metadata has a column named like the solar flux column, and no longer leaves the solar time column in the output when `solar_time_col` is not `"datetime"`.
  - `desisky-train-ldm` with a `.csv` or `.fits` `--data-path` now drops rows with non-finite conditioning from the metadata as well as from the flux and conditioning arrays.
  - The DR1 FITS file itself is correctly paired and does not need to be downloaded again. Datasets derived through the affected paths (filtered flux and metadata files, conditioning arrays, and anything trained or plotted from them) may need to be regenerated if their input was not in chronological order.
- **June 4–12, 2021 quality exclusion removed** — `KNOWN_BAD_PERIODS` is now empty. The exclusion rested on an apparent blue excess on those nights, which was an artefact of the metadata misalignment described above. With spectra and metadata correctly paired the excess is absent, and there is no evidence that these observations are contaminated.
  - `SkySpecVAC()` and the training CLIs now use all 9,176 DR1 observations by default (previously 8,995). The dark subset grows from 3,234 to 3,364 and the twilight subset from 295 to 298; the moon subset is unchanged at 1,931.
  - `filter_known_contamination`, `exclude_known_bad` and `--no-quality-filter` are unchanged and act on whatever `KNOWN_BAD_PERIODS` lists.
  - References to wildfire contamination were removed from docstrings and CLI help. The `.npz` "quality filter cannot be applied" warning in `desisky-train-vae` and `desisky-train-ldm` is only shown when a period is listed.
- **`SOLFLUX` depended on the row order of the solar flux table** — the table lists 49 timestamps twice with different values, and `attach_solar_flux` used whichever of the two rows came first after sorting. Reordering the table changed `SOLFLUX` for 17 DR1 exposures.
  - Each timestamp is now reduced to one value before matching. Rows with the same timestamp and value count once; otherwise the median of the distinct finite values is used, which for two values is their mean. Tables that rank their measurements can pass the new optional `solar_priority_col` argument, and the highest-ranked values then decide.
  - With the cached table, `SOLFLUX` changes by 0.5 sfu for 17 of the 9,176 DR1 exposures (those matched to 2022-03-26 23:00 UTC) and is unchanged for the rest. The 12 h tolerance, row order and index handling are as before.
  - The cached solar flux file is not modified, and `load_solar_flux` still returns it as stored.
- **Lunar eclipse fraction (`ECLIPSE_FRAC`) corrected** — `compute_eclipse_fraction` now returns the fraction of the lunar disk inside Earth's umbra, averaged over the exposure. Three errors are fixed:
  - In a partial eclipse the value kept rising from first to last umbral contact instead of falling after greatest eclipse.
  - Catalogue times are in Terrestrial Time but were compared with UTC exposure times, which placed every contact 69 s late.
  - Only the instant of shutter opening was evaluated. The value is now averaged over `[MJD, MJD + EXPTIME]`. Metadata without `EXPTIME` still gets the value at `MJD`.

  The fraction is computed from the geometry the catalogue implies (two circular disks, with the Moon crossing the shadow in a straight line at constant speed) instead of linear ramps scaled by the maximum coverage. It no longer depends on the altitude of the Sun or Moon at Kitt Peak.
  - In DR1, 27 exposures were taken during the eclipses of 2021-11-19 and 2022-05-16, and `ECLIPSE_FRAC` changes for 15 of them. For example, an exposure late in the recovery of the partial eclipse goes from 0.94 to 0.01. No other exposure changes.
  - `load_eclipse_catalog` now gives `MJD` and the contact times in UTC, adds `MJD_TT`, and no longer truncates total-phase durations of 100 minutes or more.
  - New `compute_eclipse_overlap` flags exposures taken between first and last penumbral contact. It records timing only: all 27 DR1 exposures are flagged, and 17 of them have a non-zero umbral fraction.
  - `scripts/prepare_training_data.py --recompute-eclipse` replaces an existing `ECLIPSE_FRAC` column. Stored `ECLIPSE_FRAC` values predate this correction, and so do the broadband models trained on them.
- `SkySpecVAC` missing file error pointed to a non-existent `desisky-data fetch skyspec` command. Now gives the correct `desisky-data fetch --version ...`

## [0.9.0] - 2026-04-24

### Added

- **NERSC Perlmutter A100 training support** — enables VAE, LDM, and broadband training on Perlmutter
  - `scripts/nersc_train_vae.py` — standalone VAE training script with `jax.lax.dynamic_slice` workaround for a CUDA graph capture bug on Perlmutter A100s
  - `scripts/prepare_training_data.py` — reproducible data prep for training (quality filters + metadata enrichment: `ECLIPSE_FRAC`, `SOLFLUX`, galactic/ecliptic coords, broadband aliases)
  - `jobs/` — SLURM job scripts for VAE, LDM (dark/moon/twilight), and broadband training on NERSC
  - `docs/NERSC_SETUP.md` — training section documenting required XLA flags (`--xla_gpu_autotune_level=0`) and when the NERSC VAE script is needed
- **Perlmutter benchmark results** in `docs/BENCHMARKS.md` — CPU and A100 GPU timings at default and 10K sample sizes
- **Analysis & research notebooks** in a new `notebooks/` directory (separate from `examples/`, which hosts user-facing tutorials):
  - `notebooks/investigate_outlier_spectra.ipynb` — investigation of anomalous LDM-generated spectra
  - `notebooks/specsim_polar_comparison.ipynb` — desisky vs specsim polar comparison
  - `notebooks/desi_data_pres.ipynb` — DESI data systems presentation companion

### Fixed

- Broadband `--data-path` + `--wandb` compatibility — `gather_full_data` previously assumed `SkyBrightnessDataset` internals; now works with `TensorDataset` loaded from user data paths
- Broadband `_save_checkpoint` — added fallback for datasets without `.metadata` (e.g. `TensorDataset` from `--data-path`)
- Duplicate quality filter messages when loading the DESI wavelength grid

## [0.8.0] - 2026-03-18

### Added

- **String-based sampler construction** — `LatentDiffusionSampler("ldm_dark")` auto-loads the pretrained model, VAE, and training metadata (sigma_data, conditioning_scaler) in one line
- `ldm_path` / `vae_path` parameters for loading custom checkpoints with auto meta-extraction
- `ValueError` with clear message when `sigma_data` is missing in Module mode
- **UMAP latent-space visualization** — `plot_latent_umap()` function in `desisky.visualization`; `umap-learn` added as optional dependency under `viz` extras
- `plot_latent_umap(fit_on=...)` parameter — fit UMAP on a reference dataset (e.g. real data) and project all points through the same mapping, for fair real-vs-generated comparisons
- **NERSC setup guide** — `docs/NERSC_SETUP.md` with environment setup, GPU inference recipe, and cache configuration for Perlmutter
- **Benchmarks** — `docs/BENCHMARKS.md` with Entropy CPU/GPU timing results; `benchmarks/timing.py` script for reproducible benchmarking

### Changed

- `LatentDiffusionSampler` first parameter renamed from `ldm_model` to `ldm`; accepts `str` (auto-load) or `eqx.Module` (manual). Positional callers `(module, vae, sigma_data)` are unaffected.
- `vae_model` parameter now defaults to `None` (auto-loads pretrained VAE) instead of being required
- `sigma_data` parameter now defaults to `None` (auto-extracted from checkpoint metadata in string mode) instead of being required
- Default `num_steps` changed from 100 to 50 (fast option)
- Renamed `TRANSPARENCY_GFA` to `transparency` in user-facing documentation and comments (programmatic column names unchanged)
- **Tutorial notebook restructured** — reordered for user-facing workflows first (quick start → data → validation → internals), added table of contents, simplified framing for users without ML background
- Latent corner plot histograms cleaned up for better readability

### Breaking

- Code using `ldm_model=` as a keyword argument must change to `ldm=`
- Code relying on `num_steps` defaulting to 100 must now pass `num_steps=100` explicitly

## [0.7.0] - 2026-03-05

### Added

- **Tutorial notebook** — `examples/00_tutorial.ipynb` covers every major capability end-to-end (data loading, enrichment, spectral analysis, broadband MLP, VAE, LDM dark/moon/twilight, validation, model I/O, training, CLI)
- **Stochastic sampler** — `sample_edm_stochastic()` implements Algorithm 2 from Karras et al. 2022 (Langevin-corrected reverse SDE). Use `sampler.sample(stochastic=True)` for diverse ensemble generation.

### Changed

- `SkySpecVAC.load()` now auto-enriches with all 5 columns (V-band, eclipse fraction, solar flux, galactic coords, ecliptic coords); the `enrich` parameter has been removed
- `load_dark_time()`, `load_sun_contaminated()`, `load_moon_contaminated()` no longer accept an `enrich` parameter

### Removed

- `00_quickstart.ipynb` — superseded by the tutorial notebook

## [0.6.0] - 2026-03-04

### Added

- **CLI training scripts** for all three model types, each with optional W&B integration:
  - `desisky-train-broadband` — Train broadband MLP on moon-contaminated data with per-band scatter+residual visualization callbacks
  - `desisky-train-vae` — Train VAE (InfoVAE-MMD) with reconstruction, latent corner, broadband CDF, and airglow CDF visualization callbacks
  - `desisky-train-ldm` — Train LDM (EDM framework) for dark/moon/twilight variants with broadband CDF, airglow CDF, latent corner comparison, and conditional validation grid callbacks
- **CLI inference scripts** for all three model types:
  - `desisky-infer-broadband` — Run broadband MLP inference, output CSV or npz
  - `desisky-infer-vae` — VAE encode+reconstruct with subset selection (full/dark/moon/twilight)
  - `desisky-infer-ldm` — Generate spectra with LDM; conditioning from real data, user file, or inline JSON
- **Multi-format data loading** for LDM training (`--data-path`):
  - `.npz` — Pre-processed data (flux, conditioning, wavelength keys)
  - `.fits` — SkySpecVAC format with automatic variant-specific quality filtering
  - `.csv` + `--flux-path` — Metadata CSV with separate `.npy` flux array
- **`plot_broadband_band_panel()`** — New 2x2 scatter+residual diagnostic panel for broadband training visualization
- `BroadbandTrainer` now supports `wandb_config` and `on_epoch_end` callback parameters (backward-compatible, both default to `None`)
- 6 new console entry points registered in `pyproject.toml`
- `docs/CLI_GUIDE.md` — Documents all CLI commands, data formats, output formats, and wandb integration
- Integration tests for all 6 CLI scripts (3 training + 3 inference)

### Changed

- `train_vae.py` — Full rewrite to use `VAETrainer` with wandb callbacks; uses raw tensors instead of `TensorDataset` for correct `VAETrainer` iteration
- `BroadbandTrainer` restructured with `train()` / `_train_loop()` pattern matching `VAETrainer` / `LatentDiffusionTrainer`

### Fixed

- LDM training encoding now uses VAE full forward pass (`vae(batch, key)["latent"]`) with reparameterization, matching the notebook pattern, instead of `vae.encode()` which returns a raw tuple
- SkySpecVAC method name mapping: `load_dark` → `load_dark_time`, `load_moon` → `load_moon_contaminated`, `load_twilight` → `load_sun_contaminated`
- LDM training and inference now apply manual metadata enrichment (`attach_solar_flux`, `add_galactic_coordinates`, `add_ecliptic_coordinates`) since `enrich=True` only adds `SKY_MAG_V_SPEC` and `ECLIPSE_FRAC`
- NaN/Inf rows in conditioning columns are now detected and removed during data loading
- `plot_conditional_validation_grid()` no longer crashes with small validation sets (e.g., 29 twilight samples): adaptive bin count and proper empty-bin handling
- `plot_cdf_comparison()` histograms now use shared bin edges between real and generated data for accurate visual comparison
- `plot_broadband_band_panel()` histogram bins reduced from 80 to 30; combined +/- sigma into single legend entry; relabeled zero-line as "0 (perfect)"
- Suppressed harmless speclite `log10` warnings from negative flux values in early-training generated spectra

## [0.5.0] - 2026-02-18

### Added

- **Weights & Biases experiment tracking** as optional dependency (`pip install desisky[wandb]`):
  - `WandbConfig` dataclass for configuring project, entity, tags, logging frequency
  - `init_wandb_run()` — sweep-aware run initialization (reuses active run inside `wandb.agent`)
  - `log_epoch_metrics()`, `log_figure()`, `finish_wandb_run()` — logging helpers
  - `eval_per_sigma_losses()` — compute EDM loss at fixed sigma levels for diagnostics
- **Spectral analysis module** `desisky.data._spectral`:
  - `measure_airglow_intensities()` — continuum-subtracted airglow emission line intensities (10 lines + 2 composites, following Noll et al. 2012)
  - `compute_broadband_mags()` — V, g, r, z broadband magnitudes via speclite
  - Constants: `LINE_BANDS`, `AIRGLOW_CDF_NAMES`, `BROADBAND_NAMES`, `FLUX_SCALE`
- **New visualization functions** in `desisky.visualization.wandb_plots` (all return matplotlib Figures, wandb-agnostic):
  - `plot_vae_reconstructions()` — original vs reconstructed spectra
  - `plot_latent_corner()` — corner/pair-plot of latent dimensions, colored by sky condition
  - `plot_latent_corner_comparison()` — corner plot comparing two latent distributions (e.g. real vs generated) with per-dimension EMD annotation
  - `plot_cdf_comparison()` — CDF + histogram with Wasserstein-1 (EMD) annotation
  - `plot_conditional_validation_grid()` — feature statistics vs conditioning variable with 16-84% CI bands
  - `plot_broadband_cdfs()` — broadband magnitude CDF comparison (convenience wrapper)
  - `plot_airglow_cdfs()` — airglow line intensity CDF comparison (convenience wrapper)
- `on_epoch_end` callback parameter on both `VAETrainer` and `LatentDiffusionTrainer` for custom per-epoch visualization logging
- `LDMTrainingConfig.early_stop_on_ema` parameter (default `True`) — early stopping and best-model saving gate on EMA validation loss instead of base model loss
- `LDMTrainingHistory.ema_val_losses` field — tracks EMA model validation loss per epoch
- Both base and EMA validation losses are now always computed and logged when EMA is enabled
- `tqdm` progress bar in both trainers (auto-detected; falls back to `print_every` when tqdm is unavailable)
- Example notebooks:
  - `07_vae_wandb_training.ipynb` — VAE training with wandb tracking, reconstruction plots, latent corner plots, and sweep example
  - `08_ldm_wandb_training.ipynb` — LDM training with wandb tracking, CDF comparisons, conditional validation grids, and sweep example
- Tests: `test_wandb_utils.py`, `test_wandb_plots.py`, `test_spectral.py`

### Changed

- `VAETrainer.train()` and `LatentDiffusionTrainer.train()` now accept optional `val_loader=None` / `test_loader=None` to train without validation (useful for final training on the full dataset after hyperparameters are validated)
- Trainers internally split into `train()` (wandb lifecycle with try/finally) and `_train_loop()` (core loop) for clean resource cleanup
- Checkpoint naming priority: user-specified `run_name` > wandb auto-generated name > default
- `LatentDiffusionTrainer._evaluate()` now takes an `eval_model` parameter to evaluate either the base or EMA model

## [0.4.0] - 2026-02-12

### Added

- EDM preconditioning framework (Karras et al. 2022) in `desisky.models.ldm`:
  - Preconditioning functions (`c_skip`, `c_out`, `c_in`, `c_noise`) and `edm_denoiser` wrapper
  - EDM constants (`EDM_SIGMA_MIN`, `EDM_SIGMA_MAX`, `EDM_P_MEAN`, `EDM_P_STD`)
  - `compute_sigma_data` utility for computing training data standard deviation
- EDM sampling via 2nd-order Heun ODE solver with Karras sigma schedule (`get_sigmas_karras`, `sample_edm`)
- Automatic conditioning normalization in `LatentDiffusionSampler` via `conditioning_scaler` parameter
- Conditioning normalization utilities (`fit_conditioning_scaler`, `normalize_conditioning`) in `desisky.training` — plain numpy, no scikit-learn dependency
- EMA (Exponential Moving Average) model tracking during LDM training (decay=0.9999)
- `val_expids` and `conditioning_scaler` stored in checkpoint metadata for reproducible inference
- `get_validation_mask` utility in `desisky.data` for identifying held-out samples from checkpoint metadata
- Tests for conditioning scaler utilities and validation mask
- Updated example notebooks (`05_ldm_inference.ipynb`, `06_ldm_training.ipynb`) for EDM API

### Changed

- `LatentDiffusionTrainer.train()` now returns 3 values `(model, ema_model, history)` instead of 2
- `LatentDiffusionSampler` now requires `sigma_data` parameter; `conditioning_scaler` enables auto-normalization of raw conditioning inputs
- LDM training uses continuous log-normal sigma sampling and EDM-weighted loss instead of discrete cosine beta schedule
- Retrained LDM checkpoints (`ldm_dark`, `ldm_moon`, `ldm_twilight`) with EDM framework — model sizes reduced from ~4.4 MB to ~1.3 MB

### Removed

- DDPM and DDIM sampling methods (`cosine_beta_schedule`, `guided_denoising_step`)
- `method` parameter from `LatentDiffusionSampler` (EDM Heun solver is now the only sampler)
- `n_T` parameter from `LDMTrainingConfig` (replaced by continuous `sigma_data`)

### Fixed

- `SkySpecVAC.get_sun_contaminated()` incorrectly used `MOONSEP` instead of `SUNSEP` for twilight filtering

## [0.3.0] - 2025-12-12

### Added

- Pre-trained Latent Diffusion Model for moon-contaminated sky spectra (`ldm_moon`)
  - Trained on observations with moon altitude > 5°, moon fraction > 0.5, and moon separation ≤ 90°
  - Conditioned on 6 observational parameters: `[OBSALT, TRANSPARENCY_GFA, SUNALT, MOONALT, MOONSEP, MOONFRAC]`
  - Enables generation of realistic moon-contaminated sky spectra for different lunar conditions
- Pre-trained Latent Diffusion Model for twilight sky spectra (`ldm_twilight`)
  - Trained on observations with sun altitude > -20° (twilight conditions)
  - Conditioned on 4 observational parameters: `[OBSALT, TRANSPARENCY_GFA, SUNALT, SUNSEP]`
  - Enables generation of realistic twilight sky spectra for different solar elevation angles
- Updated `05_ldm_inference.ipynb` with examples comparing dark-time, moon-contaminated, and twilight models
- Updated `06_ldm_training.ipynb` with twilight model training example
- Integration tests for both `ldm_moon` and `ldm_twilight` model loading and inference
- Documentation updates for all three LDM variants in README.md

## [0.1.0] - 2025-12-03

### Added

- Initial release of `desisky` package
- Pre-trained broadband model for V, g, r, z magnitude prediction from observational metadata (moon position, transparency, eclipse fraction)
- Variational Autoencoder (VAE) for sky spectra compression (7,781 wavelength bins → 8-dimensional latent space)
- Latent Diffusion Model (LDM) for generating realistic dark-time night-sky emission spectra conditioned on 8 observational parameters
- Data utilities for downloading and loading DESI DR1 Sky Spectra Value-Added Catalog (VAC) with automatic SHA-256 integrity verification
- Subset filtering methods for different observing conditions:
  - `load_dark_time()` - Non-contaminated observations (sun/moon below horizon)
  - `load_sun_contaminated()` - Twilight observations
  - `load_moon_contaminated()` - Moon-bright observations
- Data enrichment features:
  - V-band magnitude computation from spectra
  - Lunar eclipse fraction calculation
  - Solar flux integration
  - Galactic and ecliptic coordinate transformations
- Command-line interface `desisky-data` for data management (download, verify, locate)
- Multiple sampling methods for latent diffusion inference:
  - DDPM (Denoising Diffusion Probabilistic Models)
  - DDIM (Denoising Diffusion Implicit Models)
  - Heun (probability-flow ODE solver)
- Production-ready model I/O system with JSON metadata + binary weights
- Automatic caching for downloaded data and pre-trained models
- Comprehensive test suite with 123+ unit tests covering all major functionality
- Example Jupyter notebooks:
  - `00_quickstart.ipynb` - Quick introduction to loading models and data
  - `01_broadband_training.ipynb` - Train broadband model
  - `02_vae_inference.ipynb` - VAE encoding/decoding
  - `03_vae_analysis.ipynb` - Latent space analysis
  - `04_vae_training.ipynb` - Train VAE from scratch
  - `05_ldm_inference.ipynb` - Generate sky spectra with LDM
  - `06_ldm_training.ipynb` - Train LDM from scratch
- JAX/Equinox-based models with automatic differentiation for high-performance inference
- PyTorch DataLoader integration for training workflows
- Support for CPU and CUDA (GPU) installations
- MIT License

[unreleased]: https://github.com/MatthewDowicz/desisky/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/MatthewDowicz/desisky/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/MatthewDowicz/desisky/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/MatthewDowicz/desisky/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/MatthewDowicz/desisky/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/MatthewDowicz/desisky/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/MatthewDowicz/desisky/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/MatthewDowicz/desisky/compare/v0.1.0...v0.3.0
[0.1.0]: https://github.com/MatthewDowicz/desisky/releases/tag/v0.1.0
