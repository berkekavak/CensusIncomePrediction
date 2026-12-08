# Dataiku Case Study: US Census Income Prediction

> **Passed.** This solution passed the case study round of Dataiku's Data Scientist interview process.

**Company:** Dataiku · **Role:** Data Scientist (customer facing) · **Stage:** Technical assessment and presentation · **When:** May to Jun 2024

**Notebook:** [`Census Income Prediction.ipynb`](Census%20Income%20Prediction.ipynb) · **Slides:** [`census_income_prediction_slides.pptx`](census_income_prediction_slides.pptx)

> The notebook is ~24 MB because of embedded interactive Plotly charts, so GitHub may refuse to render it. Open it locally or through [nbviewer](https://nbviewer.org/github/berkekavak/CensusIncomePrediction/blob/main/Census%20Income%20Prediction.ipynb).

## The problem

Using an anonymised sample of ~300,000 individuals from the US Census archive, **identify the characteristics associated with a person earning more or less than $50,000 per year**, by building an end to end analysis and modelling pipeline: exploratory analysis, data preparation, a few competing models, model assessment, and a concise summary of findings and next steps.

The role is customer facing, so the assessment had two deliverables: the technical work, and a slide deck written for a "customer" audience ranging from novice to expert, later presented in a 15 minute role play followed by questions.

## The data

The public **Census Income (KDD)** dataset ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/117/census+income+kdd)): 40 demographic and employment attributes plus the income label.

| File | Rows |
|---|---|
| `census_income_learn.csv` | 199,523 |
| `census_income_test.csv` | 99,762 |
| `census_income_metadata.txt` | column descriptions |

To run the notebook, create a `data/` folder next to it and place the three files there.

The target is **highly imbalanced**: only about 6% of people earn more than $50K. That single fact drives most of the modelling decisions below.

![Target distribution](plots/target_categorical.png)

## Approach

### 1. Data profiler

I built a small profiler that plots every feature (bar chart with percentages for categoricals, histogram for numericals) to read the dataset quickly. Three things stood out: the imbalanced target, several heavily skewed numerical features, and a number of features that are mostly missing.

![Age distribution](plots/age_numerical.png)

### 2. Cleaning

- Placeholder values (`Not in universe`, `?`, `Do not know`) converted to missing values.
- Duplicate rows removed from the training set (199,523 → 196,294).
- `instance weight` dropped (a sampling weight, not a predictor). The pipeline also carries a rule to drop any feature with more than 90% missing values.
- Target mapped to 0/1.

### 3. Validation design

20% of the training data was held out as a **stratified validation set** (157,035 train / 39,259 validation). All model and feature selection decisions were made on the validation set; the 99,762 row test file was only used for the final comparison.

### 4. Preprocessing and feature engineering

A single `preprocess_data` function, fitted on the training split and reapplied to validation and test:

- most frequent imputation for categoricals (numericals had no missing values),
- one hot encoding (40 raw columns → 384 features),
- standard scaling for numericals,
- log transforms for skewed numerical features.

Mutual information with the target, after preprocessing:

![Top 10 mutual information scores](images/mutual_information_top10.png)

### 5. Baseline

A default XGBoost on all 384 features: **F1 0.59, balanced accuracy 0.74** on validation. Accuracy is 96%, which says nothing here: the model finds the majority class easily and only recovers 48% of high earners.

### 6. Feature selection

I compared `SelectFromModel` (Extra Trees and Random Forest) and `SelectKBest` (mutual information) by validation performance; RFECV and variance thresholding were explored but were too slow to be practical on this data. **Selection based on Extra Trees** performed best and reduced the feature set from 384 to **74** while slightly improving the baseline (F1 0.60, balanced accuracy 0.74).

### 7. Class imbalance: SMOTE

SMOTE was applied to the training split only (157,035 → 294,258 rows). Recall on high earners rose from 0.50 to 0.57 and balanced accuracy from 0.74 to 0.77.

### 8. Model comparison

Validation results after feature selection and SMOTE:

| Model | F1 (>$50K) | Balanced accuracy |
|---|---|---|
| LightGBM | 0.594 | 0.779 |
| XGBoost | 0.594 | 0.771 |
| Random Forest | 0.540 | 0.736 |
| Decision Tree | 0.446 | 0.719 |
| Logistic Regression | 0.428 | 0.866 |

Tree ensembles win on F1, but logistic regression is far ahead on balanced accuracy. I carried both families forward.

## Final models (test set, 99,762 rows)

| | Model 1: XGBoost (tuned) | Model 2: XGBoost (regularised) | Model 3: Logistic Regression |
|---|---|---|---|
| Precision (>$50K) | **0.64** | 0.29 | 0.29 |
| Recall (>$50K) | 0.57 | 0.85 | **0.88** |
| F1 (>$50K) | **0.60** | 0.43 | 0.43 |
| Balanced accuracy | 0.77 | 0.85 | **0.87** |
| ROC AUC | **0.95** | 0.94 | n/a |

- **Model 1:** XGBoost tuned with `GridSearchCV` (max depth 10, 300 trees, learning rate 0.05). Best precision and F1, but the train/validation confusion matrices showed it was overfitting.
- **Model 2:** the same model with strong regularisation (`gamma`, `reg_alpha`, `reg_lambda` in the 750 to 1000 range). Overfitting is reduced and the model becomes recall oriented: balanced accuracy rises to 0.85 at the cost of precision.
- **Model 3:** plain logistic regression. Matches the regularised XGBoost and is directly interpretable.

![ROC curve, Model 1](images/roc_model1_xgboost.png)

## What is associated with earning more than $50K?

SHAP values on the logistic regression give the direction of each effect:

![SHAP summary, logistic regression](images/shap_logistic_regression.png)

- **Weeks worked in the year** is the strongest signal: full year work pushes strongly towards >$50K.
- **Age** has a wide, positive effect.
- **Education:** bachelor's and master's degrees push clearly up.
- **Occupation and industry:** administrative/clerical roles and retail trade push down.
- **Capital income:** dividends from stocks are a strong positive signal (capital gains also rank in the top 10 by mutual information).
- **Tax filer status:** non filers are very unlikely to be high earners; joint filers are more likely.
- **Company size:** working for a larger employer pushes up.
- **Sex:** being female pushes the prediction down, a reflection of the income gap in the data, and something to handle deliberately if the model were used for decisions about individuals.

One caveat when reading the plot: with 74 correlated one hot features, individual logistic regression effects are conditional on everything else in the model, so a few of them (for example marital status next to tax filer status) are not intuitive on their own.

## Recommendation

There is no single "best" model without knowing the cost of each type of error:

- If **false positives are expensive** (wrongly flagging someone as high income), use **Model 1** for its precision.
- If **missing high earners is expensive**, use **Model 2 or 3**. They find 85 to 88% of them.
- A simple, interpretable logistic regression held its own against boosted trees here, which is worth saying to a customer who assumes tree ensembles always win.

## What I would do next

- Outlier detection before modelling.
- Hyperparameter optimisation for logistic regression, and Bayesian optimisation (Optuna) for the boosted models. I tried Optuna but it was too slow in the time available.
- Run SMOTE inside the cross validation folds. In this notebook the grid search cross validates on already oversampled data, which makes the CV score (0.96 F1) much more optimistic than validation (0.60).
- Tune the decision threshold explicitly against a business cost matrix instead of using 0.5.

## Tech stack

Python · pandas · NumPy · sklearn · XGBoost · LightGBM · imblearn (SMOTE) · SHAP · Plotly · matplotlib

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [Ride hailing demand prediction](https://github.com/berkekavak/RideHailingPrediction) (Bolt): spatial clustering, demand forecasting and a driver recommendation
- [Mobile game analytics](https://github.com/berkekavak/MobileGameAnalytics) (Dream Games): KPIs in SQL, an A/B test and purchase prediction
- [Sales probability of a loan request](https://github.com/berkekavak/LoanSalesProbability) (CHECK24): interpretable vs. black box classification
- [Entity name resolution](https://github.com/berkekavak/EntityNameResolution) (Alpas): fuzzy matching of company names
- [LLM extraction from patient interviews](https://github.com/berkekavak/PatientInterviewExtraction) (mama health): structured data from unstructured text, with evaluation

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by Dataiku. The assignment document is not included in this repository; the dataset is public and linked above.*
