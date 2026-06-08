# Urban heat exposure and census-tract aggregation

Analysis code and derived results for the manuscript:

> Johnson, D. P. *Census-tract aggregation systematically and disproportionately
> understates urban heat exposure across U.S. metropolitan areas.* (in review).

This repository reproduces the full analysis: it quantifies how summarizing
30 m Landsat surface temperature to the census tract conceals residents living
in substantially hotter blocks than their tract's assigned class, across the 54
contiguous-US metropolitan areas with at least one million residents, and
characterizes how that understatement is distributed across the population.

## Data sources

All inputs are public and re-derivable, so raw data are not stored here:

- Landsat Collection 2 Level-2 surface temperature, accessed via Google Earth Engine
- U.S. Census TIGER/Line tract, block-group, and block boundaries
- U.S. Census decennial population (block level)

The repository tracks the **derived per-metro result tables** (`data/` and/or
`outputs/` CSVs) that the figures and manuscript values are computed from. These
also serve as the machine-readable supplementary data.

## Contents

- `src/` — analysis pipeline
- `figures/` — figure-generation scripts
- `config.yaml` — run configuration  <!-- confirm this contains no keys/absolute paths before publishing -->
- derived result CSVs — per-metro outputs

## Environment

The pipeline runs in a conda environment (`gee_env`). Export your real one with:

```
conda env export --no-builds > environment.yml
```

then a user reproduces it with:

```
conda env create -f environment.yml
conda activate gee_env
earthengine authenticate     # one-time Earth Engine auth
```

## Reproducing the analysis

<!-- CONFIRM the exact order and any required arguments before publishing. -->
Run from the repository root with the `gee_env` environment active:

1. `python src/stage1_landsat.py`        — build the 30 m LST composites
2. `python src/stage1b_obs_count.py`     — per-pixel valid-observation counts
3. `python src/<analysis scripts>`       — aggregation, rate ratios, robustness
4. `python figures/fig1_mechanism.py 32820`  — figures (some take a GEOID argument)

## Citation

If you use this code or data, please cite the paper above. A permanent
versioned archive with a DOI will be linked here at publication.

## License

MIT. See [LICENSE](LICENSE).
