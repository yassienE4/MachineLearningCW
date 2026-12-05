# Used-car price predictor

Predicting the advertised price (EGP) of used cars in Egypt, as a regression problem.

- **Dataset source:** listings scraped from Hatla2ee, https://eg.hatla2ee.com/en/car/search
- **Dataset files:** `Data/raw/` (scraper output) and `Data/clean/` (exact duplicate rows and fingerprints removed; the notebook also removes listings re-posted under a new ID). The results use the `2026-10-13` snapshot. The `2026-05-25` snapshot is an earlier scrape kept for reference.
- **Notebook:** [`Notebooks/used_car_price_prediction.ipynb`](Notebooks/used_car_price_prediction.ipynb), the end-to-end pipeline: data collection, EDA, preprocessing, K-Means feature engineering, model training, hyperparameter tuning, evaluation, and the AI baseline comparison.

```
├── AI_Baseline/
│   ├── prompt.md                  # prompt given to Claude Opus 5.5 (Appendix C)
│   ├── response.md                # its full, unedited response
│   └── ai_baseline_script.py      # the script from that response, unchanged
├── Data/
│   ├── clean/
│   │   └── <date>_used_cars_cleaned.csv
│   └── raw/
│       └── <date>_used_cars_raw.csv
├── Notebooks/
│   └── used_car_price_prediction.ipynb
├── Report/
│   └── Draft1/                    # LaTeX report; appendix/ builds Appendices B and C
├── Scraper/
│   ├── clean_used_cars_csv.py
│   └── hatla2ee_scraper.py
├── .gitignore
└── README.md
```

## Running the notebook

Python 3.13 with pandas, numpy, scikit-learn (1.4 or newer), scipy, matplotlib, seaborn and lightgbm (on macOS LightGBM also needs `brew install libomp`). The notebook reloads the archived snapshot by default (`RUN_SCRAPER = False`), so it never scrapes the site again unless you change that flag.

## Personalisation

No student-ID subsample is drawn. The dataset was collected with my own scraper rather than downloaded from a public source, and Dr Batoul confirmed that the ID-based subsample is not needed. Seed 42 is used for every random step.
