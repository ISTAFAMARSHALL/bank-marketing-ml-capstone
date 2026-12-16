# Bank Marketing Subscription Prediction
## An End-to-End Machine Learning Pipeline for Marketing Optimization

**Flatiron School — Data Analytics Capstone Project 2**

---

## Interactive Dashboard

**[Launch the Live Streamlit Dashboard](https://bank-marketing-ml-capstone.streamlit.app/)**

The interactive dashboard provides six sections:

1. **Executive Overview:** Business objectives, dataset statistics, historical subscription rates, and key findings.
2. **Equal-Call Targeting:** Side-by-side targeting comparisons and an interactive outreach-capacity slider using actual validation results.
3. **Model Performance:** Validation and final test metrics, precision-recall curves, probability calibration, and conversion lift.
4. **Exploratory Analysis:** Customer demographics, campaign history, economic indicators, and temporal trends.
5. **Explainability & Fairness:** Permutation importance, subgroup sample sizes, selection rates, precision, and responsible-use limitations.
6. **Business Impact:** Interactive hypothetical campaign scenarios with adjustable contact costs and subscription values.

The selected model achieved **1.7320× conversion lift on validation** but only **0.6691× lift on the final chronological test set**, below the predefined **1.50× acceptance criterion**.

The dashboard is an educational analytical application, not a live banking prediction or automated marketing decision system.

---

## Bottom Line Up Front (BLUF)

This project investigates whether machine learning can improve bank marketing efficiency by identifying more potential term deposit subscribers when outreach capacity is limited.

The central business question is:

**How many subscribers does each targeting strategy identify with the same number of calls?**

The project uses 41,188 historical observations from the UCI Bank Marketing dataset and assumes that customer rankings are produced **before the current marketing campaign begins**.

Five initial targeting strategies are evaluated on identical chronological validation records:

1. Random selection.
2. Previous-campaign-success rule.
3. Logistic Regression.
4. Random Forest.
5. Gradient Boosting.

Additional experiments investigate class weighting and hyperparameter tuning.

The selected **Tuned Logistic Regression** model identified **228 subscribers from 1,236 validation calls**, achieving **18.45% precision and 1.7320× conversion lift**.

However, the frozen model identified only **318 subscribers from 1,236 calls on the final chronological test set**, producing **25.73% precision and 0.6691× lift**.

The simple previous-campaign-success rule identified **845 subscribers with the same 1,236 test calls**, substantially outperforming the selected machine learning model on that historical holdout period.

**Conclusion:** The machine learning pipeline was successfully developed and evaluated, but the selected model failed to meet the final business acceptance criterion. The results highlight the importance of prediction-time feature availability, appropriate baselines, chronological validation, and transparent evaluation.

**Recommendation: The model is not suitable for operational deployment without substantial additional validation.**

---

## Business Problem

A hypothetical retail bank wants to improve marketing efficiency by prioritizing customers who are more likely to subscribe to a term deposit.

Because customer outreach requires time and resources, the bank cannot necessarily contact every potential customer.

The primary business question is:

**Given a fixed number of available marketing calls, which targeting strategy identifies the greatest number of subscribers?**

The project evaluates whether machine learning provides meaningful value over two simple alternatives:

- Randomly selecting customers.
- Prioritizing customers whose previous campaigns were successful.

The proposed solution is an educational decision-support prototype. Human marketing managers would remain responsible for decisions about customer outreach.

### Business Success Criteria

The principal business metric is **conversion lift at 20% outreach capacity**.

At the same number of calls, each approach is compared using:

- Number of subscribers identified.
- Precision among selected customers.
- Subscriber capture rate.
- Conversion lift relative to the evaluation period's overall subscription rate.

The predefined acceptance criterion is **at least 1.50× conversion lift on the final chronological test set**.

Supporting technical metrics include Average Precision, ROC-AUC, F1-score, and Brier Score.

---

## Dataset

**Source:** UCI Machine Learning Repository — Bank Marketing

https://archive.ics.uci.edu/dataset/222/bank+marketing

**Selected dataset:** `bank-additional-full.csv`

Dataset characteristics:

- 41,188 historical observations.
- 20 original predictor variables.
- Binary target: `y` (yes/no).
- Historical Portuguese banking marketing campaigns from 2008–2010.

The notebook automatically downloads the dataset from the UCI repository.

### Prediction-Time Definition

The assumed scoring moment is **before the current marketing campaign begins**.

The bank ranks eligible customers using customer information and historical campaign records available before current-campaign outreach.

This decision point determines which predictors may legitimately be used.

### Leakage Prevention and Feature Availability

The following variables are explicitly excluded from predictive modeling:

| Feature | Reason for Exclusion |
|---|---|
| `duration` | Length of the current call, unavailable before outreach. |
| `campaign` | Number of contacts during the current campaign, including current-contact information. |
| `contact` | Communication type associated with the current campaign contact. |
| `month` | Month of the current campaign contact. |
| `day_of_week` | Day of the current campaign contact. |

The first pre-campaign model therefore begins with **15 original predictors**.

Customer information and prior-campaign history are retained when appropriate.

### Handling `pdays=999`

The original dataset uses `pdays=999` to indicate that a prior contact was not recorded.

The revised feature engineering distinguishes:

- Whether a previous contact was recorded.
- The actual elapsed days since a recorded prior contact.
- Whether a previous campaign resulted in success.

The value `999` is not interpreted as 999 actual elapsed days.

For customers without a recorded previous contact, elapsed days are set to zero and interpreted alongside the separate prior-contact indicator.

### Economic Feature Availability

Historical economic indicators are retained in the first implementation, including employment and consumer-confidence-related variables.

Their availability at the exact pre-campaign scoring moment has not been independently verified.

A production system would need to confirm that these values were published and accessible before the bank constructed its outreach list.

This remains a documented limitation.

---

## Methodology

The project follows the CRISP-DM framework:

1. Business understanding.
2. Data understanding.
3. Data preparation.
4. Modeling.
5. Evaluation.
6. Deployment planning.

### Data Preparation

The project includes:

- Exploratory data analysis and visualizations.
- Data quality and missing-value assessment.
- Categorical encoding.
- Numerical imputation and scaling.
- Prior-campaign feature engineering.
- Reusable scikit-learn `Pipeline` and `ColumnTransformer` objects.
- Prediction-time leakage prevention.
- Chronological training, validation, and test partitions.
- Time-aware cross-validation where appropriate.

Preprocessing is fitted using training data rather than learning transformation statistics from the validation or test partitions.

### Dataset Splits

The original dataset row order is preserved as a chronological ordering proxy.

| Partition | Records | Subscription Rate |
|---|---:|---:|
| Training | 28,831 | 5.57% |
| Validation | 6,178 | 10.65% |
| Final Test | 6,179 | 38.45% |

The 70% / 15% / 15% partition boundaries remain fixed.

The substantial differences in subscription prevalence across partitions are important when interpreting model generalization.

### Initial Models Compared

Three machine learning classifiers are trained:

- Logistic Regression.
- Random Forest Classifier.
- Gradient Boosting Classifier.

The models are compared using identical validation observations.

### Model Refinement

Additional experiments investigate:

- Class weighting.
- Unweighted Logistic Regression.
- Unweighted Random Forest.
- Logistic Regression regularization strength.
- Time-aware cross-validation.
- Probability calibration.

### Final Model Selection

The selected configuration is **Tuned Logistic Regression**.

Selection is based exclusively on the validation partition.

The primary selection criterion is the number of actual subscribers identified among the top 20% of validation records.

Tie-breakers include:

1. Higher validation Average Precision.
2. Lower validation Brier Score.

The final chronological test partition is not used for model selection, hyperparameter tuning, or subsequent reselection.

---

## Equal-Call Validation Comparison

The initial comparison evaluates five targeting approaches on the same **6,178 validation records**.

At 20% outreach capacity, every approach makes **1,236 calls**.

| Targeting Strategy | Subscribers Found | Precision@20% | Conversion Lift |
|---|---:|---:|---:|
| Random Selection (seeded draw) | 164 | 13.27% | 1.2458× |
| Previous-Success Rule | 170 | 13.75% | 1.2914× |
| Logistic Regression | 208 | 16.83% | 1.5800× |
| Random Forest | 189 | 15.29% | 1.4357× |
| Gradient Boosting | 214 | 17.31% | 1.6256× |
| **Tuned Logistic Regression (Selected)** | **228** | **18.45%** | **1.7320×** |

The tuned model was selected from the broader refinement candidate pool, while the original five approaches provide the initial instructor-requested comparison.

### Comparison Interpretation

The selected Tuned Logistic Regression model identified more subscribers at the same validation outreach capacity than the original classifiers and simple targeting rules.

The random-selection result reflects one reproducible seeded sample and should not be interpreted as the expected outcome of every random campaign.

The previous-success rule prioritizes customers with recorded successful prior campaigns, with a predetermined method for breaking ties.

Conversion lift is calculated relative to the subscription prevalence of the validation period.

These results describe retrospective targeting performance, not incremental subscriptions caused by applying a new outreach policy.

---

## Final Model Performance

The selected model was frozen before evaluation on the final chronological test partition.

| Metric | Validation | Final Test |
|---|---:|---:|
| Average Precision | 0.1770 | 0.3614 |
| ROC-AUC | 0.6185 | 0.4443 |
| Precision@20% | 18.45% | 25.73% |
| Conversion Lift@20% | 1.7320× | 0.6691× |
| Brier Score | 0.0998 | 0.3151 |

### Final Test Business Comparison

At the same 20% outreach capacity:

| Strategy | Calls | Subscribers Found | Conversion Lift |
|---|---:|---:|---:|
| Random Selection (seeded draw) | 1,236 | 491 | 1.0331× |
| Previous-Success Rule | 1,236 | 845 | 1.7779× |
| Tuned Logistic Regression | 1,236 | 318 | 0.6691× |

### Business Interpretation

The selected model identified **318 subscribers among the top-ranked 1,236 customers** in the final test period.

At the test period's overall subscription rate of approximately 38.45%, an equally sized selection would be expected to contain approximately 475 subscribers.

The selected model therefore captured fewer subscribers than the full-period average would suggest.

The previous-success rule identified 845 subscribers with the same number of calls.

This demonstrates that a more complex machine learning model does not necessarily outperform a simple business rule when evaluated on a later historical period.

### Acceptance Criterion

**Predefined target:** 1.50× conversion lift on the final chronological test set.

**Observed final result:** 0.6691× conversion lift.

**Status: Acceptance criterion not met.**

The original final test results are retained without additional model tuning or selection based on holdout outcomes.

---

## Explainability and Fairness

### Model Explainability

Model interpretation includes:

- Logistic Regression coefficient analysis.
- Permutation feature importance.
- Historical campaign and customer-feature associations.

Permutation importance measures changes in validation prediction quality when individual features are shuffled.

Feature importance reflects predictive associations rather than causal relationships.

The feature set excludes current-campaign contact timing and activity from the predictive model.

### Fairness and Subgroup Evaluation

The project evaluates potential differences in outreach selection across customer age and occupation groups.

Subgroup reporting includes:

- Total number of records.
- Total observed subscribers.
- Number selected for outreach.
- Subscribers found among selected customers.
- Selection rate.
- Precision among selected customers.

Results require careful interpretation, especially where subgroup sample sizes or selected counts are small.

Observed selection differences do not automatically establish discrimination, but they warrant additional fairness, privacy, and compliance review before operational deployment.

---

## Business Impact Analysis

The interactive dashboard includes an illustrative campaign calculator.

Users can adjust:

- Number of outreach contacts.
- Hypothetical cost per contact.
- Hypothetical value per subscription.

The calculator compares hypothetical outcomes at the observed validation-period baseline rate and the selected model's historical top-20% validation conversion rate.

These scenarios do not represent realized financial returns.

In particular:

- Observed subscription rates are retrospective.
- Costs and subscription values are assumed.
- The analysis does not establish causal incremental conversions.
- The final test performance does not support relying on validation outcomes to forecast future performance.

A prospective randomized controlled pilot would be needed to evaluate the real business impact of changing outreach policies.

---

## Limitations

### Temporal Distribution Shift

Subscription prevalence changes substantially across historical periods.

The model's ranking performance deteriorated on the final chronological test partition.

### Probability Calibration

Final test probability calibration deteriorated relative to validation.

Predicted probabilities should not be treated as reliable estimates for later campaigns without additional evaluation.

### Feature Availability

The pre-campaign feature policy removes current-campaign variables, but historical economic indicator release timing requires further verification.

### Historical Dataset

The data describe Portuguese banking campaigns from 2008–2010.

Results are not directly validated for modern banking customers or different financial institutions.

### Observational Data

The dataset records historical marketing contacts.

It does not establish how the model would perform on every eligible customer or whether changing outreach decisions causes additional subscriptions.

### Customer Identification

The archive does not provide reliable unique customer identifiers suitable for a customer-level deployment workflow.

### Fairness

Subgroup differences in selection rates and precision require additional investigation.

### Business Acceptance

The selected model failed to reach the final 1.50× lift requirement.

**The model is not recommended for operational deployment.**

---

## Project Files

The GitHub repository contains or is intended to contain the following project resources:

| File or Directory | Purpose |
|---|---|
| `Bank_Marketing_Capstone_Project_2.ipynb` | Main machine learning analysis and evaluation notebook |
| `dashboard/app.py` | Interactive Streamlit dashboard |
| `validation_capacity_results.csv` | Validation targeting results across outreach capacities |
| `figures/` | Exploratory, model evaluation, explainability, and fairness visualizations |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Version-control exclusions |
| `README.md` | Project overview, methodology, findings, and setup instructions |

The notebook also generates `model_manifest.json`, containing model configuration and reproducibility metadata.

Some generated artifacts may be recreated when the notebook is executed rather than permanently stored in version control.

---

## How to Reproduce

### Requirements

- Python 3.11 or another compatible Python version.
- Jupyter Notebook or Google Colab.
- Internet access for the initial dataset download.

### Local Installation

Clone the repository:

```bash
git clone https://github.com/ISTAFAMARSHALL/bank-marketing-ml-capstone.git

cd bank-marketing-ml-capstone
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook Bank_Marketing_Capstone_Project_2.ipynb
```

### Execute the Analysis

1. Open the main Jupyter notebook.
2. Restart the Python kernel.
3. Execute all cells in order, beginning with the first.
4. The notebook downloads the UCI Bank Marketing dataset when needed.
5. Review the exploratory analysis and preprocessing outputs.
6. Confirm the chronological split and model comparisons.
7. Review the five-strategy equal-call validation comparison.
8. Confirm the validation-selected model and final holdout evaluation.
9. Review subgroup analysis and business findings.
10. Confirm the generated figures, `model_manifest.json`, and `validation_capacity_results.csv`.

The complete notebook is intended to execute without relying on variables from previous sessions.

### Run the Streamlit Dashboard Locally

```bash
streamlit run dashboard/app.py
```

The dashboard reads saved visualization files from `figures/` and targeting comparison results from `validation_capacity_results.csv`.

For the full interactive outreach-capacity comparison, ensure that the CSV exists in the repository root.

---

## Technologies

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- SciPy
- Jupyter Notebook
- Google Colab
- Streamlit
- Plotly
- GitHub
- Streamlit Community Cloud

---

## Future Improvements

- Investigate the causes of temporal distribution shift.
- Evaluate the predictive value and stability of prior-campaign features.
- Independently verify economic indicator availability at scoring time.
- Evaluate model calibration across additional chronological periods.
- Investigate whether simple business rules generalize more reliably than machine learning classifiers.
- Explore richer and more recent customer datasets.
- Perform additional subgroup fairness and sensitivity analyses.
- Improve the reliability of pre-campaign customer eligibility data.
- Compare outreach strategies in a prospective randomized controlled pilot.
- Investigate deployment only if future evaluations demonstrate acceptable business performance.

---

## References

UCI Machine Learning Repository. *Bank Marketing Dataset.*

https://archive.ics.uci.edu/dataset/222/bank+marketing

Moro, S., Cortez, P., & Rita, P. (2014).

*A Data-Driven Approach to Predict the Success of Bank Telemarketing.*

Decision Support Systems, 62, 22–31.

UCI Bank Marketing Dataset Field Definitions.

https://github.com/AlexGLiu/UCI_bank_marketing/blob/master/bank-additional-names.txt

---

## Author

**ISTAFAMARSHALL**

Flatiron School — Data Analytics Capstone Project 2
