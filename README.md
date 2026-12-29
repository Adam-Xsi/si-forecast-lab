# si-forecast-lab

Fits growth curves to the training compute of notable AI models and shows the results as interactive charts. The project measures how fast training compute has grown in the past and how uncertain that measurement is. It is part of my study log, [learning-in-public](https://github.com/Adam-Xsi/learning-in-public).

Interactive charts: [site/index.html](site/index.html) (a static page that can be served with GitHub Pages).

![Training compute of notable AI models, 1950 to 2026](site/assets/compute-growth.png)

## What this is and what it does not claim

This repository:

- loads a fixed snapshot of Epoch AI's dataset of notable AI models;
- fits an exponential trend (a straight line on a log scale) and reports the doubling time with a bootstrap confidence interval;
- fits a logistic curve in log space as a saturating alternative and checks whether the data identify a ceiling;
- compares periods and subsets to see whether growth has been constant;
- exports the charts as interactive HTML and as PNG images.

This repository does not claim:

- that training compute will keep growing at the fitted rate;
- that growth in compute implies the same growth in capabilities, which also depends on algorithms, data and how compute is used;
- that any date for superintelligence or for a slowdown can be read off these curves;
- that a fitted logistic ceiling is a physical or economic limit.

Trend lines continued past the last data point are illustrations of the fitted curve, not predictions.

## Data sources

| Dataset | Source | Snapshot | License |
| --- | --- | --- | --- |
| Notable AI models | [Epoch AI, Data on AI models](https://epoch.ai/data/ai-models) | Downloaded 29 December 2026 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

The snapshot contains 1,119 notable models published between 1950 and 17 December 2026. 550 of them have a training compute estimate and are used for fitting. Coverage is thinner for recent models: 182 of 449 notable models published since 2023 have an estimate. Details, checksum and processing steps are in [docs/sources.md](docs/sources.md).

## Models

**Exponential fit.** Least squares of log10(training compute) on the publication year. The slope is the growth in orders of magnitude per year. The doubling time is log10(2) divided by the slope. The 95% confidence interval comes from a nonparametric bootstrap with 5,000 resamples of the models (seed 0).

**Logistic fit.** A logistic curve fitted to log10(training compute), which allows growth to slow toward a ceiling. The ceiling counts as identified only if the fitted midpoint lies near the observed years and the ceiling is no more than 3 orders of magnitude above the largest observed value. Otherwise the curve is close to a straight or still accelerating segment, and the fit says nothing about a ceiling.

**Law of accelerating returns.** Kurzweil described long-run growth in computation per constant dollar as a sequence of exponentials whose rate itself increases. This repository checks the weaker, testable part of that idea: whether the doubling time of training compute was shorter after 2010 than before.

## Results

All numbers below were computed from the snapshot of 29 December 2026 with `python -m si_forecast_lab.charts`. Full output is in [docs/results.json](docs/results.json).

| Subset | Models | Growth per year | Doubling time, months | 95% bootstrap CI | R squared |
| --- | --- | --- | --- | --- | --- |
| Notable models, all years | 550 | 2.14x | 10.9 | 9.9 to 11.8 | 0.76 |
| Notable models, before 2010 | 62 | 1.50x | 20.5 | 17.0 to 25.6 | 0.69 |
| Notable models, since 2010 | 488 | 4.27x | 5.7 | 5.4 to 6.1 | 0.67 |
| Frontier models, since 2010 | 72 | 4.59x | 5.5 | 5.3 to 5.7 | 0.97 |
| Notable models since 2010, excluding speculative estimates | 429 | 4.33x | 5.7 | 5.4 to 6.0 | 0.68 |

![Doubling time by subset](site/assets/growth-by-period.png)

- Since 2010, training compute of notable models has doubled about every 5.7 months (95% CI 5.4 to 6.1), a growth of 4.27x per year. This is consistent with Epoch AI's published estimate of about 6 months for the period since 2010.
- Before 2010, the doubling time was about 20.5 months (95% CI 17.0 to 25.6). The intervals for the two periods do not overlap, so the data show faster growth after 2010 than before. This matches the change between eras described by Epoch AI.
- Frontier models since 2010 follow a tighter trend (R squared 0.97) with a similar doubling time of 5.5 months.
- Removing estimates marked as speculative changes the doubling time since 2010 only slightly, from 5.73 to 5.68 months.

![Exponential and logistic fits](site/assets/model-comparison.png)

- For notable models since 2010, the logistic fit bends toward a ceiling near 1e28.5 FLOP. Its residual error is 1.61 orders of magnitude, compared with 1.64 for the exponential fit. The improvement is small, and the fit describes all notable models, including many well below the frontier, so it is not evidence that frontier compute is slowing down. For frontier models since 2010, the logistic fit does not identify a ceiling and fits no better than the exponential (residual error 0.45 for both).
- Over all years since 1950, the logistic fit does not identify a ceiling. Its midpoint lies far in the future, and it fits better than a single exponential (residual error 1.64 against 2.11 orders of magnitude) because growth sped up around 2010.

## Assumptions and uncertainty

- **Estimates, not measurements.** Many training compute values are estimated by Epoch AI and can be off by a substantial factor, especially recent models whose training details are not public.
- **Selection.** Only notable models are included, and only those with a compute estimate. If missing estimates are more common for certain kinds of models, the fitted trend can shift.
- **Bootstrap intervals** describe sampling variation across the models in the snapshot. They do not include the uncertainty of individual compute estimates, so the true uncertainty is larger than the intervals shown.
- **Model choice.** An exponential fit assumes a constant growth rate over the fitted period. Splitting at 2010 follows Epoch AI's division into eras; other split years would give somewhat different numbers.
- **Independence.** Models are treated as independent observations, although models from the same lab or family can be related.
- **Logistic ceiling.** The logistic fit is sensitive to the mix of small and large models in each year. A ceiling in this fit is a property of the curve.

## Quickstart

The pinned dependencies in `requirements.txt` need Python 3.12 or newer. Exporting the PNG charts also needs Chrome or Chromium, which Kaleido uses for rendering.

```bash
git clone https://github.com/Adam-Xsi/si-forecast-lab.git
cd si-forecast-lab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m si_forecast_lab.load     # rebuild data/processed/ from data/raw/
python -m si_forecast_lab.charts   # fit models, write site/ and docs/results.json
pytest                             # run the tests
```

Open `site/index.html` in a browser to view the interactive charts.

## Structure

```
si-forecast-lab/
  README.md
  LICENSE                  MIT license for the code
  requirements.txt
  pyproject.toml
  data/
    raw/                   Epoch AI snapshot, unchanged, with its license note
    processed/             cleaned dataset and summary, rebuilt by load.py
  src/si_forecast_lab/
    load.py                download and processing
    fits.py                exponential fit with bootstrap CI, logistic fit
    charts.py              analysis, interactive site and PNG export
  notebooks/               notes on planned extensions
  docs/
    sources.md             data source, license, processing
    results.json           all fitted numbers
  tests/
  site/                    index.html and PNG charts
```

## License

Code is under the [MIT License](LICENSE), copyright 2026 Adam-Xsi.

Data in `data/raw/` and derived values in `data/processed/` come from Epoch AI and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit: Epoch AI, "Data on AI models", https://epoch.ai/data/ai-models.
