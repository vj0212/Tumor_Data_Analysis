# Tumor data analysis | Reproducing a recorded label

**Educational classification study · Python, scikit-learn and Streamlit**

Can a classifier reproduce the risk flag in a tabular dataset when records with the same ID stay together? The supplied CSV contains **5,010 rows and 5,000 distinct IDs**. A random split by row can put the same ID on both sides of the evaluation.

[Data preparation](Data_PreProcessing.py) · [Model comparison](Training_And_Evaluation.py) · [Logistic regression study](Tune_Features.py) · [Interactive example](UI.py)

## What the scores mean

The target is the file's existing `High-Risk Flag`. Its derivation, clinical validity and original cohort provenance have not been independently established. Some columns are already imputed or standardised upstream. Label construction and preprocessing could inflate scores. **Use synthetic inputs for the demo. Never use these results for diagnosis, treatment or individual risk assessment.**

The scripts normalise column names, reserve a fifth of the ID groups and keep that partition out of model selection. Each development fold fits its own mean imputation and scaling. ID, diagnosis and collection date stay outside the feature set.

| Model | Mean development ROC AUC across five grouped folds |
| --- | ---: |
| Logistic regression | 0.7846 |
| Random forest | 0.7823 |
| Support vector machine | 0.7607 |

The development winner scored **0.7865 ROC AUC** on the 1,002 reserved rows. At the default threshold it identified 100 of 282 positive labels, missing 182. This distinction matters because an overall ranking score alone says little about errors at one threshold. The separate tuning exercise uses the same partition. It does not provide a second independent evaluation.

## Run from a clean checkout

Use Python 3.12 in a fresh virtual environment. The local path reads [the included CSV](Tumor_Data_Cleaned.csv). No database credentials are needed.

```bash
python -m pip install -r requirements.txt -c reference-versions.txt
python -m unittest -v test_project
python Automation.py
python Data_PreProcessing.py
python Training_And_Evaluation.py
python Tune_Features.py
python check_predictions.py
```

The preparation, comparison and tuning scripts create local files in `artifacts/`. The older Joblib snapshots in the repository root are historical. Current scripts use only your local build. Only load serialized objects you generated or trust.

| Optional path | How to use it |
| --- | --- |
| Interactive example | Install `streamlit` and run `python -m streamlit run UI.py` after tuning. This demo uses the complete logistic pipeline. |
| Explanations | Install `shap` and `matplotlib`, then run `python Shap.py`. The bars describe model behaviour on transformed inputs. |
| Fourth candidate | Install `xgboost`, then use `python Training_And_Evaluation.py --xgboost` to repeat selection with an extra model. |
| MySQL | Install `sqlalchemy` and `pymysql`. Set `MYSQL_USER` and `MYSQL_PASSWORD` outside the repository. The default database is `bio_pipeline` on localhost. Use `python Automation.py --mysql` followed by `python Data_PreProcessing.py --mysql`. |
| dbt | If you maintain a separate dbt project and profile, add `--dbt-project PATH` to the MySQL import. The project is external. |

[Automation.py](Automation.py) validates the CSV by default. The optional database import fails on an existing table unless you explicitly request `--replace`, which replaces its contents. [The Windows launcher](run_automation.bat) forwards the same arguments using the active Python environment.

## Reproducibility

The example results used Python 3.12, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0 with split seed 42. [Tests](test_project.py) check the record counts, label handling, disjoint groups, numeric transformations and local-only default.

Run [check_predictions.py](check_predictions.py) after training to compare the held-out confusion counts and ranking score with the report. It also checks that the full pipeline used by Streamlit agrees with the tuned classifier on the same transformed rows. [Automated checks](.github/workflows/checks.yml) rebuild from CSV, exercise SHAP and open both UI modes without a database connection.
