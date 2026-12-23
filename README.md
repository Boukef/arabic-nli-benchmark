# Native Language Identification from Arabic Learner Texts

Predicts a learner's **mother tongue** from the Arabic text they wrote, and benchmarks **28 scikit-learn classifiers** on the same feature set.

![Classifier benchmark](nli_ml_results/results.png)

## Task and data
- **Source:** Arabic Learner Corpus (https://www.arabiclearnercorpus.com/), obtained under licence.
- **The dataset is not included in this repository.** To reproduce the results you need to obtain the corpus yourself and prepare a CSV with columns `text` and `mothertongue`.
- Native Arabic speakers (790 texts, the largest class) were excluded, so the task is to tell apart learners with different mother tongues.
- The 6 largest remaining classes were kept (minimum 10 samples each):

| Mother tongue | Texts |
|---------------|------:|
| Chinese | 76 |
| Urdu | 64 |
| Malay | 46 |
| French | 44 |
| Fulani | 36 |
| English | 35 |
| **Total** | **301** |

Stratified split: 240 train / 61 validation. Always predicting the biggest class would give about 25% accuracy.

## Method
**Features (234 dimensions)**
- Word TF-IDF (1 to 2-grams) reduced to 150 dimensions with truncated SVD (LSA)
- Character TF-IDF (2 to 5-grams, `char_wb`) reduced to 75 dimensions with LSA
- 9 hand-made statistics: character, word and sentence counts, average word length, unique-word ratio, digit ratio, punctuation density, diacritic ratio, stopword ratio

**Model selection**
- Every suitable scikit-learn classifier is discovered automatically, then tuned with a grid search
- Hyperparameters are chosen with 3-fold stratified cross-validation on the training set only; the validation set is used once to report results
- Metrics: accuracy, balanced accuracy, weighted F1

## Results (validation set, 61 samples)

| Model | CV accuracy | Val accuracy | Balanced acc. | Weighted F1 |
|-------|------------:|-------------:|--------------:|------------:|
| **Logistic Regression** | 0.5208 | **0.5738** | 0.4985 | 0.5448 |
| K-Nearest Neighbors | 0.4833 | 0.5410 | 0.4700 | 0.5323 |
| Linear Discriminant Analysis | 0.5167 | 0.5410 | 0.4509 | 0.4955 |
| Linear SVC | 0.4958 | 0.5410 | 0.4777 | 0.5207 |
| MLP | 0.4458 | 0.5410 | 0.4810 | 0.5289 |
| SVC | 0.4917 | 0.5410 | 0.4724 | 0.5163 |
| Ridge Classifier CV | 0.4375 | 0.5246 | 0.4648 | 0.5134 |
| SGD Classifier | 0.5125 | 0.5246 | 0.4486 | 0.4824 |
| Ridge Classifier | 0.5167 | 0.5246 | 0.4648 | 0.5084 |
| Multinomial NB | 0.4708 | 0.5082 | 0.4252 | 0.4677 |

Tree-based models for comparison: Gradient Boosting 0.4426, Random Forest 0.4262, Extra Trees 0.4098, AdaBoost 0.3279, Decision Tree 0.2131.
The full table of all 28 models is written to `final_results.csv` when you run the project.

### Takeaways
- The best model reaches about **57% accuracy against a 25% majority baseline** on a 6-class problem.
- **Linear and simple models** (Logistic Regression, Linear SVC, SVC, LDA, Ridge) are at or near the top. Tree ensembles and boosting score lower (about 41 to 44%) and single decision trees score about 21%.
- **Treat the top models as roughly tied.** With only 61 validation texts, one sample is about 1.6 points, so differences among the top 10 are within noise.

## Project structure
```
.
├── main.py                  # entry point
├── requirements.txt
└── arabic_nli/
    ├── config.py            # paths, class selection, feature sizes, exclusions
    ├── data.py              # loading and class filtering
    ├── features.py          # text stats, SafeTruncatedSVD, FeatureUnion
    ├── grids.py             # hyperparameter grids
    ├── grid_search.py       # grid search runner
    ├── plotting.py          # charts
    └── pipeline.py          # main orchestration
```

## How to run
```bash
pip install -r requirements.txt
python main.py
```
1. Put your CSV (columns `text`, `mothertongue`) at the path set in `arabic_nli/config.py` (`DATA_PATH`).
2. Results, per-model CV tables, `final_results.csv` and charts are saved to `./nli_ml_results/`.

A full run took about 3 minutes on a Colab CPU.

## Limitations
- Very small dataset (301 texts) and a single train/validation split, so no confidence intervals
- Classes are imbalanced and the second 6 languages were not explored
- No per-class error analysis (confusion matrix) yet

## Tech stack
Python, scikit-learn, pandas, NumPy, matplotlib

## Author
Buokef · [https://www.linkedin.com/in/boukef/]
