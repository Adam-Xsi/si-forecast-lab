# Data sources

## Epoch AI - Data on AI models (notable models)

| Field | Value |
| --- | --- |
| Publisher | Epoch AI |
| Dataset page | https://epoch.ai/data/ai-models |
| File used | Notable AI models, https://epoch.ai/data/notable_ai_models.csv |
| Local copy | data/raw/notable_ai_models.csv |
| Downloaded | 29 December 2026, 22:32 (UTC+5) |
| File date in the Epoch AI archive | 29 December 2026 |
| SHA-256 | 20be400a7d0426e1005fa88dc706104b11b946ab7a35e171fed4b114c9a39774 |
| Rows | 1,119 notable models, of which 550 have a training compute estimate |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |
| License note from the archive | data/raw/epoch_ai_models_README.md |

Epoch AI states: "Epoch AI's data is free to use, distribute, and reproduce provided the source and authors are credited under the Creative Commons Attribution license." The dataset page links that license to CC BY 4.0. The snapshot is redistributed here unchanged, with attribution. The MIT license in this repository covers the code only and does not apply to the data.

Suggested citation:

> Epoch AI, 'Data on AI models'. Published online at epoch.ai. Retrieved from 'https://epoch.ai/data/ai-models' [online resource]. Accessed 29 December 2026.

### Definitions used from the source

- **Notable model**: a model that meets at least one of Epoch AI's criteria, such as a state-of-the-art improvement on a recognized benchmark, more than 1,000 citations, historical relevance, or significant use.
- **Frontier model**: in this dataset, a model that was among the top models by training compute at the time of its release (the "Frontier model" column).
- **Training compute**: floating-point operations (FLOP) used to train the model. Where the developer did not report it, Epoch AI estimates it from the architecture and training data or from hardware and training time. The "Confidence" column (Confident, Likely, Speculative) describes how reliable the estimate is.
- **Coverage**: Epoch AI notes that the list is not exhaustive and depends on publicly available information. In this snapshot, 550 of 1,119 notable models have a training compute estimate, and 182 of 449 notable models published since 2023 do.

### Processing

`python -m si_forecast_lab.load` reads the raw file and writes `data/processed/notable_models_compute.csv` and `data/processed/dataset_summary.json`. It keeps the columns model, organization, publication date, domain, training compute, parameters, confidence and frontier flag; drops rows without a publication date or with missing or non-positive training compute; adds a fractional publication year (year + (day of year - 1) / 365.25) and log10 of training compute; and sorts by date. `python -m si_forecast_lab.load --download` fetches the latest file from Epoch AI first, which will change the results if Epoch AI has updated the data.

## References consulted for method

- Epoch AI, "The training compute of notable AI models has been doubling roughly every six months" (2024), https://epoch.ai/data-insights/compute-trend-post-2010. Uses a log-linear regression on notable models since 2010 and reports 4.7x growth per year (90% CI 4.3x to 5.2x) on its 2024 data.
- Epoch AI, "Compute trends across three eras of machine learning", https://epoch.ai/blog/compute-trends. Describes a doubling time of about 20 months before deep learning and about 6 months after 2010.
- Our World in Data, "Computation used to train notable AI models", https://ourworldindata.org/grapher/computation-used-to-train-notable-artificial-intelligence-systems. Charts the same Epoch AI data on a log scale and documents reported versus estimated compute.
- R. Kurzweil, "The Law of Accelerating Returns" (2001), https://en.wikipedia.org/wiki/The_Law_of_Accelerating_Returns. The original statement of accelerating growth in computation per constant dollar.

These references are used for comparison only. No numbers from them are copied into the results; all results in this repository are computed from the snapshot above.
