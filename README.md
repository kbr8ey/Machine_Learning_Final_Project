# Predicting NBA Shot Outcomes

DS 4021 Final Project. Eli Johnson and Eliab Efrem.

We use play-by-play data from the 2025-26 NBA season to predict whether a shot attempt is made or missed, and compare which model predicts it best.

## Contents of this repository

This repository holds everything for the project: the data, the descriptive analysis notebook, each group member's modeling notebook, the final evaluation on the reporting set, saved outputs, and the final report.

### Section 1: Software and platform

- Jupyter notebooks (run in VS Code with the Jupyter extension)
- Operating system: macOS 15
- Eli (descriptive analysis, Student 1 notebook): Python 3.13.9, pandas 2.3.3, numpy 2.3.5, scikit-learn 1.7.2, matplotlib 3.10.6, pyarrow (to read the .parquet files)
- Eliab (Student 2 notebook, final evaluation): Python 3.13.5, PyTorch 2.15.0, pandas 2.3.3, scikit-learn 1.8.0, numpy, matplotlib, pyarrow

The notebooks run with either set of versions. To install the packages:

pip install -r requirements.txt

### Section 2: Map of the documentation

```
Machine_Learning_Final_Project/
├── README.md
├── requirements.txt
├── final_report.pdf                          final written report
├── Data/
│   ├── development_set.parquet               80% development set, used for all modeling
│   └── reporting_set.parquet                 20% reporting set, only used in the final evaluation
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb            summary statistics and exploratory plots
│   ├── student1_logreg_boosting.ipynb        Eli: penalized logistic regression and gradient boosting
│   ├── student2_neural_network.ipynb         Eliab: PyTorch neural network
│   └── final_reporting_set_evaluation.ipynb  model comparison, best model refit and scored on the reporting set
└── OUTPUT/
    ├── student1_cv_fold_metrics.csv          CV scores for each fold (logistic regression, gradient boosting, baseline)
    ├── student1_cv_summary.csv               mean and SD of CV scores (Student 1 models)
    ├── student1_logreg_grid.csv              all logistic regression hyperparameters tried
    ├── student1_boosting_grid.csv            all gradient boosting hyperparameters tried
    ├── student2_nn_cv_fold_metrics.csv       CV scores for each fold (neural network)
    ├── student2_nn_cv_summary.csv            mean and SD of CV scores (neural network)
    ├── student2_nn_hyperparameter_search.csv all neural network hyperparameters tried
    ├── cv_model_comparison.csv               CV results of each best model side by side
    ├── reporting_set_results.csv             final model's results on the reporting set
    └── figures/
        ├── class_balance.png                 made vs missed shots
        ├── shot_distance.png                 shot distance and make rate by distance
        ├── make_rate_shot_type.png           make rate for the most common shot types
        ├── shot_chart.png                    where shots are taken and make rate by location
        ├── game_context.png                  make rate by period and time left
        ├── correlation.png                   correlation matrix of the numeric features
        ├── cv_model_comparison.png           CV ROC-AUC of each model
        └── reporting_set_evaluation.png      confusion matrix and ROC curve on the reporting set
```

### Section 3: Group member responsibilities

| Group member | Role | Assigned modeling task | Notebook |
|---|---|---|---|
| Eli Johnson | Student 1 | Penalized logistic regression (Lasso / Ridge) and Gradient Boosting (HistGradientBoostingClassifier) | NOTEBOOKS/student1_logreg_boosting.ipynb |
| Eliab Efrem | Student 2 | Neural network implemented and trained in PyTorch | NOTEBOOKS/student2_neural_network.ipynb |

Shared work: Eli did the descriptive analysis and the cross-validation model comparison (Section 1 of the final evaluation notebook). Eliab refit the selected model and evaluated it on the reporting set (Sections 2 to 4 of the final evaluation notebook). We wrote the final report together.

All three models are compared using the same development set, the same 5-fold StratifiedKFold split (shuffle=True, random_state=42), and the same main metric (ROC-AUC), along with accuracy, F1 and confusion matrices. The selected model, gradient boosting, was evaluated once on the reporting set.
