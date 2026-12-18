Tree-model experiment

Project layout
Place clean_data.py and run_experiment.py in the scripts directory.
Place the workbook one directory above that directory at data/MLNN_assignment_data_2026A.xlsx.
Install the packages listed in requirements.txt and run:

    python run_experiment.py

The workbook path is resolved relative to clean_data.py. Printed paths are
relative to the script directory. The run writes results_summary.json and a
visuals/ directory directly in the script directory.

Data and splits
Seed: 733. The 84/16 test is nested inside the 69/31 test. Tidied matching
records are grouped before domain masking, so masking never merges distinct
original groups. All workbook records are assigned to a test, fitting set, or
the shared curve sample. A fifth of the common training groups is reserved
once and excluded from both searches and both tests. It is also excluded from
all final model fits and is used only for log-loss curves.

Models and preprocessing
Random Forest and XGBoost each have default and tuned fits on both cuts. Each
cut/model uses RandomizedSearchCV with 25 uniform parameter draws and five
StratifiedGroupKFold folds. Searches select on log loss. Both model types use
uniform sample weighting and one thread; XGBoost uses binary:logistic with
logloss evaluation. Domain masks and missing flags run in the fold pipeline,
then fold-local medians and scaling are fitted. Age below 18 or above 100 is
masked; zero BMI, Insulin, SkinThickness, BloodPressure, and Glucose are masked.

Outputs
results_summary.json is strict JSON with the ten ordered test scores led by
PR AUC and ROC AUC, confusion counts, each fit's resolved model settings,
XGBoost booster configurations, named importances, age errors, search results,
and curve log losses. Age tables include Missing / Out of range; empty groups
have a null error rate.

visuals/ contains four EDA charts, eight confusion matrices, eight importance
plots, two age-error tables, and eight log-loss curves. The class chart uses
Observations and the 65.1% reference. Density medians use charcoal #222222.
Curve labels mark 1, 10, 20, 30, 40, and 50 trees with spacing around labels
and legends. All PNGs use Blues and are exported at 300 dpi.
