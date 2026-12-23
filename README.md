# Arabic Native Language Identification: scikit-learn Benchmark

Benchmarks every suitable scikit-learn classifier on Arabic learner texts to
predict the writer's mother tongue.

## Layout

```
arabic_nli_benchmark/
├── main.py                   # entry point
├── requirements.txt
└── arabic_nli/
    ├── config.py             # all settings (paths, classes, dims, exclusions)
    ├── stopwords.py          # built-in Arabic stopwords
    ├── logger.py             # logging setup
    ├── data.py               # dataset loading and class filtering
    ├── features.py           # text stats, SafeTruncatedSVD, FeatureUnion
    ├── grids.py              # hyperparameter grids per classifier
    ├── grid_search.py        # grid search runner
    ├── plotting.py           # result and feature-variance charts
    └── pipeline.py           # main() orchestration
```

## Run

```bash
pip install -r requirements.txt
python main.py
```

Set the dataset path in `arabic_nli/config.py` (`DATA_PATH`, default
`/content/NLI_xy.csv`, columns: `text`, `mothertongue`).
Results are written to `./nli_ml_results/`.
