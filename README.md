# Predicting NBA Shot Outcomes

DS 4021 Final Project. Eli Johnson and Eliab Efrem.

We use play-by-play data from the 2025-26 NBA season to predict whether a shot attempt is made or missed, and compare which model predicts it best.

## Contents of this repository

This repository holds everything for the project: the data, the descriptive analysis notebook, each group member's modeling notebook, the final evaluation on the reporting set, saved outputs, and the final report.

### Section 1: Software and platform

- Python 3.13.9
- Jupyter notebooks (run in VS Code with the Jupyter extension)
- Packages: pandas 2.3.3, numpy 2.3.5, scikit-learn 1.7.2, matplotlib 3.10.6, seaborn 0.13.2, pyarrow (to read the .parquet files), PyTorch (neural network notebook)
- Operating system: macOS 15

To install the packages:

pip install -r requirements.txt

### Section 2: Map of the documentation

```
Machine_Learning_Final_Project/
├── README.md
├── requirements.txt
├── final_report.pdf                          (to be added)
├── Data/
│   ├── development_set.parquet               80% training set, used for all modeling
│   └── reporting_set.parquet                 20% reporting set, only used in the final evaluation
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb            exploratory plots and summary statistics
│   ├── student1_logreg_boosting.ipynb        Eli: penalized logistic regression and gradient boosting
│   ├── student2_neural_network.ipynb         Eliab: PyTorch neural network (to be added)
│   └── final_reporting_set_evaluation.ipynb  best model refit and scored on the reporting set
└── OUTPUT/
    ├── student1_cv_fold_metrics.csv          CV scores for each fold (Student 1 models)
    ├── student1_cv_summary.csv               mean and SD of CV scores (Student 1 models)
    ├── student1_logreg_grid.csv              all logistic regression hyperparameters tried
    └── student1_boosting_grid.csv            all gradient boosting hyperparameters tried
```

### Section 3: Group member responsibilities

| Group member | Role | Assigned modeling task | Notebook |
|---|---|---|---|
| Eli Johnson | Student 1 | Penalized logistic regression (Lasso / Ridge) and Gradient Boosting (HistGradientBoostingClassifier) | NOTEBOOKS/student1_logreg_boosting.ipynb |
| Eliab Efrem | Student 2 | Neural network implemented and trained in PyTorch | NOTEBOOKS/student2_neural_network.ipynb |

Both models are compared using the same development set, the same 5-fold StratifiedKFold split (shuffle=True, random_state=42), and the same metrics (ROC-AUC as the main metric, plus accuracy, F1 and confusion matrices).
