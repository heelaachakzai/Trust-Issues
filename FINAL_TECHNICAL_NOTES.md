# Final technical checks

Light mode: explicit Plotly font, legend, axes and colorbar colors; Streamlit chart theme disabled to avoid overriding them. Browser test remains required.

Confusion matrices: all 12 saved model/threshold rows reconcile with precision, recall, F1 and the 61,503 held-out records. This verifies saved counts, not independent predictions.

Multivariate OLS: seven numeric predictors, training-only median imputation and scaling, same stratified 60/20/20 split. Injected a synthetic extreme value (1000 standardized units in income and credit) into one training row; validation remains unchanged. MSE rose from 0.0709433 to 0.0715872; standardized credit coefficient fell from 0.07242 to 0.00770. Out-of-range predictions persisted (8.07% baseline, 7.50% perturbed). This demonstrates sensitivity, not a full-pipeline refit.

Missingness: all 121,925 training non-car owners lack car age, versus 4 of 62,581 car owners; strong evidence of structural missingness. Missing occupation has payment difficulty rate 6.49% versus 8.80% observed. Missing emergency-state data has rate 9.22% versus 7.04% observed. Bonferroni-adjusted associations challenge MCAR for those fields; MAR is plausible but not established, and MNAR cannot be excluded. Non-significance does not establish MCAR. Structural indicators and imputation should be learned from training only. Existing pipeline does not explicitly distinguish all structural nulls.

Batch test: run `python -m src.final_checks batch` in original environment (scikit-learn 1.5.2). Local environment 1.8.0 cannot deserialize original model. Test compares ten batch predictions against individual predictions and rejects empty/missing-column inputs. Upload data/batch_demo.csv in dashboard for UI test.

Lasso: run `python -m src.final_checks lasso` in original environment. This refits only selected Lasso configuration, records iterations and convergence warnings, and does not overwrite trained models. Local attempt timed out; no convergence claim is made. Does not verify historical CV folds.
