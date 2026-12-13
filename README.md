
# Bank Marketing Subscription Prediction
## An End-to-End Machine Learning Pipeline for Marketing Optimization

**Flatiron School — Data Analytics Capstone Project 2**



## Interactive Dashboard

**[Launch the Live Streamlit Dashboard](https://bank-marketing-ml-capstone.streamlit.app/)**

The dashboard provides five sections:

1. **Executive Overview:** Business objectives, dataset statistics, and key findings.
2. **Model Performance:** Validation and test metrics, precision-recall curves, calibration, and conversion lift.
3. **Business Impact:** Historical top-20% targeting results and an interactive hypothetical campaign calculator.
4. **Exploratory Analysis:** Customer demographics, prior campaign outcomes, economic indicators, and temporal trends.
5. **Explainability & Fairness:** Permutation importance, age-group selection rates, and responsible-use limitations.

The final model achieved **1.20× conversion lift** on the chronological holdout test set, below the predefined **1.50× acceptance criterion**.

The dashboard is an educational analytical application, not a live banking prediction or marketing decision system.

### Bottom Line Up Front (BLUF)

This project developed an end-to-end machine learning pipeline to predict which bank customers are more likely to subscribe to a term deposit before a marketing contact.

Three classification algorithms were compared using chronological validation: Logistic Regression, Random Forest, and Gradient Boosting.

The selected unweighted Logistic Regression achieved **2.04x conversion lift on validation**, but only **1.20x lift on the final held-out test period**, below the proposed 1.50x target.

**Conclusion:** The pipeline was successfully developed and evaluated, but the model did not meet the predefined business acceptance criteria. Further validation and development are recommended before any operational pilot.

## Business Problem

A hypothetical retail bank wants to improve marketing efficiency by prioritizing customers with a higher likelihood of subscribing to a term deposit.

The business question is:

Can machine learning identify likely subscribers before outreach, improving customer prioritization under limited marketing capacity?

The system is designed as a decision-support prototype. Human managers remain responsible for marketing decisions.

## Dataset

**Source:** UCI Machine Learning Repository — Bank Marketing

https://archive.ics.uci.edu/dataset/222/bank+marketing

**Selected dataset:** `bank-additional-full.csv`

- 41,188 historical observations
- 20 original predictors
- Binary target: `y` (yes/no)
- Portuguese banking campaigns, 2008–2010

The notebook downloads the dataset from UCI automatically.

### Leakage Prevention

The `duration` variable is excluded because the current call's duration is not known before contact.

Other campaign features are used under documented prediction-time availability assumptions.

## Methodology

The project follows the CRISP-DM framework:

1. Business understanding
2. Data understanding
3. Data preparation
4. Modeling
5. Evaluation
6. Deployment planning

### Data Preparation

- Exploratory data analysis and visualizations
- Categorical encoding
- Numerical imputation and scaling
- Contact-history feature engineering
- scikit-learn Pipeline and ColumnTransformer
- Leakage-aware feature selection
- Chronological train/validation/test splitting

### Dataset Splits

| Partition | Records | Subscription Rate |
|---|---:|---:|
| Training | 28,831 | 5.57% |
| Validation | 6,178 | 10.65% |
| Test | 6,179 | 38.45% |

The original row order is preserved to approximate chronological evaluation.

### Models Compared

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

Limited hyperparameter tuning and temporal cross-validation were used to compare candidate configurations.

The final selected model is **unweighted Logistic Regression, C=1.0**.

## Final Results

| Metric | Validation | Final Test |
|---|---:|---:|
| Average Precision | 0.2088 | 0.4535 |
| ROC-AUC | 0.6702 | 0.5985 |
| Precision@20% | 21.76% | 46.04% |
| Conversion Lift@20% | 2.04x | 1.20x |
| Brier Score | 0.0915 | 0.2712 |

### Business Interpretation

The model identified 569 subscribers among the top-ranked 1,236 customers in the final test period.

An equally sized selection at the test period's overall subscription rate would be expected to contain approximately 475 subscribers.

The observed difference is descriptive and retrospective. It does not demonstrate additional subscriptions caused by model-assisted outreach.

The final conversion lift of 1.20x did not meet the predefined target of 1.50x.

## Explainability and Fairness

Model interpretation included Logistic Regression coefficients and permutation importance.

The analysis identified prior-contact history and campaign timing as influential features.

Exploratory subgroup analysis also revealed differences in outreach selection rates by age and occupation.

These differences require additional review before any operational use.

## Limitations

- Significant distribution shift across historical periods
- Deterioration in final test probability calibration
- Failure to meet the final conversion-lift target
- Historical Portuguese banking dataset
- No unique customer identifier
- Prediction-time availability assumptions for campaign features
- Observational rather than causal business analysis
- Potential fairness concerns

The model is not approved or recommended for production deployment.

## Project Files

- `Bank_Marketing_Capstone_Project_2.ipynb` — main analysis and machine learning notebook
- `requirements.txt` — Python dependencies
- `.gitignore` — files excluded from version control
- `README.md` — project overview, results, and setup instructions

Additional visualization and dashboard resources will be added as those deliverables are completed.

## How to Reproduce

1. Download or clone this repository.
2. Install the dependencies from `requirements.txt`.
3. Open `Bank_Marketing_Capstone_Project_2.ipynb` in Jupyter Notebook or Google Colab.
4. Run the cells in order, starting from the first cell.
5. The notebook downloads the selected UCI dataset when needed.
6. Review the generated figures and model evaluation outputs.

Local setup:

```bash
pip install -r requirements.txt
jupyter notebook Bank_Marketing_Capstone_Project_2.ipynb
```

An internet connection is required for the initial dataset download.

## Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter Notebook, Google Colab.

## Future Improvements

- Investigate temporal distribution shift
- Evaluate probability recalibration
- Explore richer and more recent datasets
- Conduct additional subgroup fairness reviews
- Validate model stability across more campaign periods
- Conduct a controlled prospective evaluation before operational use

## References

UCI Machine Learning Repository. Bank Marketing Dataset.
https://archive.ics.uci.edu/dataset/222/bank+marketing

Moro, S., Cortez, P., & Rita, P. (2014).
A Data-Driven Approach to Predict the Success of Bank Telemarketing.
Decision Support Systems, 62, 22–31.

## Author

ISTAFAMARSHALL

Flatiron School — Data Analytics Capstone Project 2
