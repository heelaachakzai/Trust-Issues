# Viva preparation

Why ROC-AUC? It measures ranking across thresholds under imbalance.

Why frequency encoding? It reduces high-cardinality expansion using training-fold category frequencies.

Why threshold tuning? It trades precision for recall using validation data.

Why not OLS? Predictions may fall outside [0,1].

Why Gradient Boosting? Highest saved cross-validation AUC.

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