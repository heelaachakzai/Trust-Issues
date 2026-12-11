# TRUST ISSUES — revised results

Gradient Boosting selected by five-fold CV ROC-AUC.

| model             | configuration      |   cv_auc |   cv_std |   test_auc |   threshold |   precision |   recall |     f1 |   log_loss |   brier |
|:------------------|:-------------------|---------:|---------:|-----------:|------------:|------------:|---------:|-------:|-----------:|--------:|
| Vanilla logistic  | {}                 |   0.7490 |   0.0024 |     0.7525 |      0.5000 |      0.5118 |   0.0131 | 0.0255 |     0.2477 |  0.0681 |
| Vanilla logistic  | {}                 |   0.7490 |   0.0024 |     0.7525 |      0.1473 |      0.2340 |   0.4167 | 0.2997 |     0.2477 |  0.0681 |
| Ridge balanced    | {'model__C': 0.01} |   0.7491 |   0.0025 |     0.7523 |      0.5000 |      0.1626 |   0.6854 | 0.2629 |     0.5887 |  0.2016 |
| Ridge balanced    | {'model__C': 0.01} |   0.7491 |   0.0025 |     0.7523 |      0.6496 |      0.2275 |   0.4397 | 0.2998 |     0.5887 |  0.2016 |
| Lasso balanced    | {'model__C': 0.01} |   0.7495 |   0.0026 |     0.7522 |      0.5000 |      0.1615 |   0.6824 | 0.2612 |     0.5893 |  0.2018 |
| Lasso balanced    | {'model__C': 0.01} |   0.7495 |   0.0026 |     0.7522 |      0.6158 |      0.2094 |   0.4933 | 0.2940 |     0.5893 |  0.2018 |
| Decision tree     | {}                 |   0.7069 |   0.0063 |     0.7111 |      0.5000 |      0.1604 |   0.5795 | 0.2512 |     0.6167 |  0.2141 |
| Decision tree     | {}                 |   0.7069 |   0.0063 |     0.7111 |      0.6402 |      0.2136 |   0.3297 | 0.2592 |     0.6167 |  0.2141 |
| Random forest     | {}                 |   0.7262 |   0.0025 |     0.7344 |      0.5000 |      0.1877 |   0.5120 | 0.2747 |     0.5218 |  0.1702 |
| Random forest     | {}                 |   0.7262 |   0.0025 |     0.7344 |      0.5249 |      0.2030 |   0.4491 | 0.2797 |     0.5218 |  0.1702 |
| Gradient boosting | {}                 |   0.7589 |   0.0039 |     0.7633 |      0.5000 |      0.5949 |   0.0234 | 0.0450 |     0.2445 |  0.0674 |
| Gradient boosting | {}                 |   0.7589 |   0.0039 |     0.7633 |      0.1425 |      0.2417 |   0.4499 | 0.3145 |     0.2445 |  0.0674 |

## Error analysis

|   threshold |    tn |   fp |   fn |   tp |
|------------:|------:|-----:|-----:|-----:|
|    0.5      | 56459 |   79 | 4849 |  116 |
|    0.142522 | 49529 | 7009 | 2731 | 2234 |

The tuned threshold reduces false negatives but increases false positives. Threshold selected on validation, evaluated on held-out test.

## Coefficients

Ridge_balanced_odds: 257 coefficients; 0 exactly zero; L2 norm 1.1918. Comparisons also reflect class weighting, not regularization alone.

Vanilla_logistic_odds: 257 coefficients; 0 exactly zero; L2 norm 1.5990. Comparisons also reflect class weighting, not regularization alone.

Lasso_balanced_odds: 257 coefficients; 132 exactly zero; L2 norm 0.9352. Comparisons also reflect class weighting, not regularization alone.

## OLS

Out-of-range predictions: 11.93%.

## Statistical tests

| feature             | test         |     statistic |            p |
|:--------------------|:-------------|--------------:|-------------:|
| CODE_GENDER         | chi-square   | 555.281       | 2.64446e-121 |
| NAME_CONTRACT_TYPE  | chi-square   | 176.803       | 2.41799e-40  |
| NAME_EDUCATION_TYPE | chi-square   | 598.517       | 3.24444e-128 |
| AMT_INCOME_TOTAL    | Mann-Whitney |   1.31719e+09 | 3.73457e-18  |
| AMT_CREDIT          | Mann-Whitney |   1.31567e+09 | 3.65611e-17  |

P-values indicate evidence against the null, not effect size or causality.

## Limitations

Missingness mechanisms cannot be established from observed data alone. Scores are not validated for operational lending.

Run `python -m streamlit run app.py` in the existing environment. No retraining required. Run `python -m src.analysis` for supplemental analysis. Keep raw data and models out of public GitHub.
