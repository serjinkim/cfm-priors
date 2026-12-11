# When Does a Wider Prior Help a Causal PFN?

Class project for 9.520 (PhD Statistical Learning Theory). Code and results for the paper
*When Does a Wider Prior Help a Causal PFN?* (Serjin Kim and Weichen Nie, 2026). Paper: *link to
be added*.

Causal prior-data fitted networks (PFNs) learn an estimator from simulated tasks. A wider
simulation prior covers more mechanisms, but each mechanism then gets a smaller share of a fixed
training budget. In a linear-Gaussian treatment-effect model the Bayes estimator is exact for every
prior, so the gain a network realizes from adding a task family can be compared with the exact
Bayes gain. This repository contains:

- the task families, their exact Bayes estimators, and the evaluation sets (`src/cpfn/priors`);
- the exact Bayes map over 875,900 prior expansions (`scripts/b0_map.py`);
- the GPT-2 PFN, its trainer, and the training configurations of every study (`src/cpfn/pfns`,
  `configs/`);
- the analysis scripts and the committed results they produced (`scripts/`, `analysis/`,
  `results/`), from which every figure and table of the paper can be rebuilt without a GPU.

## Install

```bash
conda env create -f env/environment.yml      # CPU; env/environment-gpu.yml for training on CUDA
conda activate cpfn
pip install -e .
pytest -m "not slow"
```

## Reproduce

[REPRODUCE.md](REPRODUCE.md) lists, for each figure and table of the paper, the command that
rebuilds it from `results/`, and the full pipeline from the evaluation sets to the trained networks.
In short:

```bash
scripts/download_assets.sh          # the exact Bayes map's 148 MB table (GitHub release asset)
scripts/reproduce_figures.sh        # every figure and table into outputs/, CPU only
```

Data written by the code (evaluation sets, runs) goes to `$CPFN_DATA`, by default `./data`.

## Layout

| Path | Contents |
| --- | --- |
| `src/cpfn/priors/` | task families, samplers, exact Bayes estimators, evaluation sets |
| `src/cpfn/models/`, `src/cpfn/pfns/` | the GPT-2 backbone, task streams, curriculum, trainer, readout |
| `src/cpfn/eval/` | the Bayes map, risk decomposition, design rules, prior-expansion statistics |
| `scripts/` | command-line entry points: evaluation sets, Bayes map, configs, training, summaries |
| `analysis/` | report tables and figures (`make_report.py`), the Bayes-map and out-of-prior analyses |
| `configs/` | the training cells of every study (JSON, one file per cell; the seed is a flag) |
| `results/` | the committed summaries, tables and per-run evaluation summaries |
| `tests/` | unit and end-to-end tests on synthetic data |

Study names in the code and the paper:

| Code | Paper |
| --- | --- |
| `b0` | the exact Bayes map (Section 5) |
| `s2` | the near additions, the main network experiment (Sections 6.1, 6.2) |
| `s2b` | the far additions (Section 6.3) |
| `b1` | the earlier experiment at learning rate 1e-3 (Appendix C) |
| `b2`, `b3`, `b4` | the exposure and family-label, trajectory and dilution, and capacity controls (Appendix C) |
| `run0` | the K = 1 reference cell |

## Labels in the outputs

The analysis outputs keep the labels used while the study ran:

- Study 1, Study 2 and Study 2b are `b1`, `s2` and `s2b` (table above).
- "Registered" and "confirmatory" mark the hypotheses, tests and decision rules fixed before the
  network results were seen; "exploratory" and "descriptive" mark the rest. The registration
  documents are not part of this release. The registered analyses are the code paths of
  `scripts/prior_summary.py` selected by `configs/b1/analysis_spec.json` and
  `configs/s2/analysis_spec.json`; tags such as `s2-v1` name commits of the development repository.
- H2: for near additions the network-Bayes gap lies within ±0.1 R (equivalence test on P', Q_j
  and S). H3:
  the added family's excess grows with the prior size K. H4: at K = 1, extra exposure removes more
  than half of that excess.
- Rule 1.4 is the instability rule and `line41` the reading of each conclusion beside the collapse
  diagnostic (`scripts/prior_summary.py`, `scripts/collapse_ref.py`). Items 11, 12 and 13 are H2's
  power rule, the singleton-offset family term and the seed-mode rule; `--f12` and `--f14` read the
  seed-correlation check and the per-seed curves of the K = 1 reference cell (`results/b1/checks/`).
- B0-, B1G-, B2-, B3-, B4-, CL and X0 ids name exploratory analyses; each output JSON states its
  question.

## Third-party code

The GPT-2 backbone (`src/cpfn/models/gpt2.py`) and the curriculum (`src/cpfn/pfns/curriculum.py`)
are ported from MIT-licensed code; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT; see [LICENSE](LICENSE).
