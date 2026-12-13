
# ============================================================
# BANK MARKETING ML CAPSTONE
# INTERACTIVE STREAMLIT DASHBOARD
# ============================================================
#
# Flatiron School - Data Analytics Capstone Project 2
#
# Educational decision-support prototype.
# No live banking predictions or customer data.
#
# ============================================================

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Bank Marketing ML Capstone",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"

DASHBOARD_URL = (
    "https://bank-marketing-ml-capstone.streamlit.app/"
)

GITHUB_URL = (
    "https://github.com/ISTAFAMARSHALL/"
    "bank-marketing-ml-capstone"
)

UCI_URL = (
    "https://archive.ics.uci.edu/"
    "dataset/222/bank+marketing"
)

# Final results from the completed notebook.
TRAIN_PREVALENCE = 0.0557
VALIDATION_PREVALENCE = 0.1065
TEST_PREVALENCE = 2376 / 6179

VALIDATION_LIFT = 2.0434
TEST_LIFT = 1.1972
LIFT_TARGET = 1.50

TEST_TOP20_CONTACTS = 1236
TEST_TOP20_SUBSCRIPTIONS = 569
TEST_TOP20_RATE = (
    TEST_TOP20_SUBSCRIPTIONS
    / TEST_TOP20_CONTACTS
)


# ============================================================
# 2. SHARED HELPER FUNCTIONS
# ============================================================

def show_figure(filename, caption=None):
    """Display a saved PNG figure from the repository."""

    figure_path = FIGURES_DIR / filename

    if figure_path.is_file():
        st.image(
            str(figure_path),
            use_container_width=True
        )

        if caption:
            st.caption(caption)

    else:
        st.info(
            f"Figure not available: {filename}. "
            "Check the figures directory in GitHub."
        )


def section_intro(title, description):
    """Display a consistent section heading."""

    st.subheader(title)
    st.write(description)


def show_research_warning():
    """Explain limitations of the historical results."""

    st.warning(
        "These results are retrospective and observational. "
        "The model did not meet the 1.50× final test lift "
        "criterion and is not recommended for deployment."
    )


# ============================================================
# 3. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📊 ML Capstone")
    st.caption("Bank Marketing Subscription Prediction")

    st.divider()

    st.markdown("### Project Information")

    st.write("**Institution:** Flatiron School")
    st.write("**Project:** Data Analytics Capstone 2")
    st.write("**Model:** Logistic Regression")
    st.write("**Dataset:** UCI Bank Marketing")

    st.divider()

    st.markdown("### Project Links")

    st.link_button(
        "GitHub Repository",
        GITHUB_URL,
        use_container_width=True
    )

    st.link_button(
        "UCI Dataset",
        UCI_URL,
        use_container_width=True
    )

    st.divider()

    st.markdown("### Final Evaluation")

    st.metric(
        "Test ROC-AUC",
        "0.5985"
    )

    st.metric(
        "Test Conversion Lift",
        "1.20×"
    )

    st.caption("Required benchmark: ≥ 1.50×")

    st.divider()

    st.caption(
        "Historical research project using "
        "Portuguese bank marketing data "
        "from 2008–2010."
    )


# ============================================================
# 4. PAGE HEADER
# ============================================================

st.title("Bank Marketing Subscription Prediction")

st.caption(
    "An End-to-End Machine Learning Pipeline "
    "for Marketing Optimization"
)

st.markdown(
    "**Flatiron School — Data Analytics Capstone Project 2**"
)

st.info(
    "Research prototype only. The selected model "
    "achieved 2.04× conversion lift on validation "
    "but only 1.20× on the final chronological test, "
    "below the predefined 1.50× acceptance target."
)


# ============================================================
# 5. DASHBOARD NAVIGATION
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Executive Overview",
    "Model Performance",
    "Business Impact",
    "Exploratory Analysis",
    "Explainability & Fairness"
])


# ============================================================
# TAB 1 - EXECUTIVE OVERVIEW
# ============================================================

with tab1:

    st.header("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dataset Records",
        "41,188"
    )

    c2.metric(
        "Models Compared",
        "3"
    )

    c3.metric(
        "Final Test ROC-AUC",
        "0.5985"
    )

    c4.metric(
        "Final Test Lift",
        "1.20×"
    )

    st.divider()

    section_intro(
        "Business Problem",
        "A hypothetical retail bank wants to prioritize "
        "customers more likely to subscribe to a term "
        "deposit before marketing contact."
    )

    st.markdown("""
    This project develops an end-to-end machine learning
    pipeline to estimate subscription probabilities and
    evaluate whether predictive ranking can improve
    marketing resource allocation.

    The project compares three classification algorithms:

    1. Logistic Regression
    2. Random Forest
    3. Gradient Boosting

    **Selected model:** Unweighted Logistic Regression,
    with regularization strength C = 1.0.

    The system is an educational decision-support
    prototype, not an automated banking decision system.
    """)

    st.divider()

    st.subheader("Historical Subscription Rates")

    prevalence = pd.DataFrame({
        "Period": [
            "Training",
            "Validation",
            "Final Test"
        ],
        "Subscription Rate (%)": [
            TRAIN_PREVALENCE * 100,
            VALIDATION_PREVALENCE * 100,
            TEST_PREVALENCE * 100
        ]
    })

    fig = px.bar(
        prevalence,
        x="Period",
        y="Subscription Rate (%)",
        text="Subscription Rate (%)",
        title="Subscription Prevalence Across Time"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_title="Subscription Rate (%)",
        xaxis_title="Dataset Partition"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.warning(
        "Subscription prevalence increased substantially "
        "between the training and test periods. "
        "This historical distribution shift limits "
        "the reliability of forward-looking predictions."
    )

    st.divider()

    st.subheader("Bottom Line Up Front")

    st.markdown("""
    The machine learning pipeline was successfully
    implemented, with reproducible preprocessing,
    chronological validation, model comparison,
    explainability, and fairness analysis.

    The selected model achieved **2.04× lift on
    validation** but only **1.20× on the final test**.

    Because the final result is below the 1.50× target
    and probability calibration deteriorated, the
    model is **not recommended for operational use**.

    The project illustrates the importance of
    independent testing and transparent reporting
    when machine learning models face distribution shift.
    """)


# ============================================================
# TAB 2 - MODEL PERFORMANCE
# ============================================================

with tab2:

    st.header("Model Performance")

    section_intro(
        "Validation vs. Final Test",
        "The selected Logistic Regression model was "
        "evaluated on later historical records using "
        "an untouched chronological holdout test set."
    )

    performance = pd.DataFrame({
        "Metric": [
            "Average Precision",
            "ROC-AUC",
            "Precision@20%",
            "Lift@20%",
            "Brier Score"
        ],
        "Validation": [
            0.2088,
            0.6702,
            0.2176,
            VALIDATION_LIFT,
            0.0915
        ],
        "Final Test": [
            0.4535,
            0.5985,
            TEST_TOP20_RATE,
            TEST_LIFT,
            0.2712
        ]
    })

    st.dataframe(
        performance,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Higher Average Precision, ROC-AUC, and lift "
        "are generally preferable. Lower Brier scores "
        "indicate better probability prediction quality. "
        "Average Precision is sensitive to prevalence."
    )

    st.divider()

    st.subheader("Conversion Lift Comparison")

    lift_data = pd.DataFrame({
        "Period": [
            "Validation",
            "Final Test"
        ],
        "Conversion Lift": [
            VALIDATION_LIFT,
            TEST_LIFT
        ]
    })

    fig = px.bar(
        lift_data,
        x="Period",
        y="Conversion Lift",
        text="Conversion Lift",
        title="Conversion Lift at Top 20% Outreach Capacity"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}×",
        textposition="outside"
    )

    fig.add_hline(
        y=LIFT_TARGET,
        line_dash="dash",
        line_color="red",
        annotation_text="Target: 1.50×"
    )

    fig.update_layout(
        yaxis_title="Conversion Lift",
        yaxis_range=[0, 2.5]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    show_research_warning()

    st.divider()

    st.subheader("Precision-Recall Analysis")

    left, right = st.columns(2)

    with left:
        st.markdown("**Validation Period**")
        show_figure(
            "validation_precision_recall.png"
        )

    with right:
        st.markdown("**Final Test Period**")
        show_figure(
            "final_test_pr_curve.png"
        )

    st.caption(
        "Precision-recall curves evaluate the model's "
        "ability to identify subscribers across "
        "classification thresholds."
    )

    st.divider()

    st.subheader("Probability Calibration")

    left, right = st.columns(2)

    with left:
        st.markdown("**Model Calibration Comparison**")

        show_figure(
            "tuned_logistic_calibration.png"
        )

    with right:
        st.markdown("**Final Test Calibration**")

        show_figure(
            "final_test_calibration.png"
        )

    st.warning(
        "Mean predicted probability on the final test "
        "period was approximately 21.95%, while the "
        "observed subscription rate was 38.45%. "
        "The model substantially underestimated "
        "subscription probabilities."
    )

    st.divider()

    st.subheader("Model Selection Rationale")

    st.markdown("""
    Unweighted Logistic Regression (C = 1.0) was
    selected based on validation ranking performance,
    top-20% targeting lift, and probability quality.

    A separate hyperparameter search selected C = 0.1,
    but it did not improve validation performance.

    The selected model was frozen before evaluating
    the final chronological test period.

    The final test results were reported without
    additional model selection or tuning.
    """)


# ============================================================
# TAB 3 - BUSINESS IMPACT
# ============================================================

with tab3:

    st.header("Illustrative Business Impact")

    st.write(
        "Explore hypothetical outreach scenarios using "
        "observed final test-period subscription rates."
    )

    st.info(
        "This calculator is not a live prediction tool. "
        "It extrapolates historical conversion rates "
        "to illustrate potential differences under "
        "specified assumptions."
    )

    st.divider()

    st.subheader("Final Test Targeting Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Top-Ranked Contacts",
        f"{TEST_TOP20_CONTACTS:,}"
    )

    c2.metric(
        "Observed Subscriptions",
        f"{TEST_TOP20_SUBSCRIPTIONS:,}"
    )

    c3.metric(
        "Observed Top-20% Rate",
        f"{TEST_TOP20_RATE:.2%}"
    )

    historical_comparison = pd.DataFrame({
        "Selection": [
            "Test-Period Average",
            "Model Top 20%"
        ],
        "Subscription Rate (%)": [
            TEST_PREVALENCE * 100,
            TEST_TOP20_RATE * 100
        ]
    })

    fig = px.bar(
        historical_comparison,
        x="Selection",
        y="Subscription Rate (%)",
        text="Subscription Rate (%)",
        title="Historical Test-Period Conversion Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The full test-period average provides an "
        "observational benchmark, not a randomized "
        "control group."
    )

    st.divider()

    st.subheader("Interactive Campaign Scenario")

    contacts = st.slider(
        "Planned outreach contacts",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100
    )

    left, right = st.columns(2)

    with left:

        cost_per_contact = st.number_input(
            "Hypothetical cost per contact ($)",
            min_value=0.0,
            value=5.0,
            step=1.0
        )

    with right:

        value_per_subscription = st.number_input(
            "Hypothetical value per subscription ($)",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

    baseline_rate = TEST_PREVALENCE
    model_rate = TEST_TOP20_RATE

    baseline_subs = contacts * baseline_rate
    model_subs = contacts * model_rate

    contact_cost = contacts * cost_per_contact

    baseline_net = (
        baseline_subs * value_per_subscription
        - contact_cost
    )

    model_net = (
        model_subs * value_per_subscription
        - contact_cost
    )

    net_difference = model_net - baseline_net

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Baseline Expected Subscriptions",
        f"{baseline_subs:.1f}"
    )

    c2.metric(
        "Modeled Top-20% Subscriptions",
        f"{model_subs:.1f}"
    )

    c3.metric(
        "Illustrative Net Difference",
        f"${net_difference:,.2f}"
    )

    scenario_results = pd.DataFrame({
        "Scenario": [
            "Test-Period Average",
            "Model Top 20%"
        ],
        "Expected Subscriptions": [
            baseline_subs,
            model_subs
        ],
        "Hypothetical Net Value ($)": [
            baseline_net,
            model_net
        ]
    })

    st.dataframe(
        scenario_results.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "These results are hypothetical extrapolations, "
        "not realized financial returns or causal "
        "estimates of marketing effectiveness. "
        "The selected-customer rate applies to the "
        "top-ranked 20% of the historical test sample. "
        "For larger scenarios, a sufficiently large "
        "eligible customer population is assumed."
    )

    st.divider()

    st.subheader("Business Recommendation")

    st.markdown("""
    The final model achieved approximately
    **1.20× conversion lift**, below the
    predefined **1.50× acceptance target**.

    Although the model identified higher-ranking
    customers, the improvement was insufficient
    to justify a controlled business pilot under
    the project's original criteria.

    Further investigation of distribution shift,
    probability calibration, and fairness is
    recommended before operational use.
    """)


# ============================================================
# TAB 4 - EXPLORATORY DATA ANALYSIS
# ============================================================

with tab4:

    st.header("Exploratory Data Analysis")

    st.write(
        "Examine historical subscription patterns "
        "across customer characteristics, campaign "
        "interactions, economic indicators, and time."
    )

    st.divider()

    section_intro(
        "Subscription Distribution",
        "The dataset contains 41,188 records, with "
        "4,640 subscriptions and an overall "
        "subscription rate of approximately 11.27%."
    )

    show_figure(
        "target_distribution.png"
    )

    st.caption(
        "Class imbalance is one reason accuracy "
        "alone is not sufficient to assess the model."
    )

    st.divider()

    st.subheader("Customer Demographics")

    left, right = st.columns(2)

    with left:

        show_figure(
            "age_by_subscription.png"
        )

        show_figure(
            "conversion_by_job.png"
        )

    with right:

        show_figure(
            "conversion_by_education.png"
        )

    st.caption(
        "Historical differences across demographic "
        "groups are observational and do not establish "
        "causal relationships."
    )

    st.divider()

    st.subheader("Previous Campaign Interactions")

    left, right = st.columns(2)

    with left:

        show_figure(
            "previous_campaign_outcome.png"
        )

    with right:

        show_figure(
            "campaign_contact_frequency.png"
        )

    st.markdown("""
    Previous campaign outcomes were strongly
    associated with later subscription behavior.

    Customers with a previous successful outcome
    had a substantially higher historical subscription
    rate than customers without a previous success.

    Contact frequency also varied with conversion,
    although repeated contacts may reflect previous
    unsuccessful outreach rather than a causal effect.
    """)

    st.divider()

    st.subheader("Economic Indicators")

    show_figure(
        "numeric_correlation_heatmap.png"
    )

    st.caption(
        "Spearman correlations describe associations "
        "between numerical features and subscription "
        "outcomes. They should not be interpreted "
        "as causal effects."
    )

    st.divider()

    st.subheader("Temporal Distribution Shift")

    left, right = st.columns(2)

    with left:

        show_figure(
            "subscription_by_month.png"
        )

    with right:

        show_figure(
            "chronological_conversion_trend.png"
        )

    st.warning(
        "Subscription rates changed sharply across "
        "chronological record blocks. Month-level "
        "aggregation also combines observations "
        "from multiple years. This historical change "
        "is a major limitation of the predictive model."
    )


# ============================================================
# TAB 5 - EXPLAINABILITY AND FAIRNESS
# ============================================================

with tab5:

    st.header("Explainability and Fairness")

    st.write(
        "Review which predictors influence model "
        "ranking and examine subgroup differences "
        "in proposed outreach selection."
    )

    st.divider()

    st.subheader("Permutation Feature Importance")

    show_figure(
        "permutation_importance.png",
        "Permutation importance measures the reduction "
        "in validation Average Precision when an "
        "original input feature is shuffled."
    )

    st.info(
        "Features related to prior campaign interactions "
        "and timing were influential. Importance "
        "represents predictive association rather "
        "than a causal relationship."
    )

    st.divider()

    st.subheader("Selection Rates by Age Group")

    show_figure(
        "fairness_age_selection.png"
    )

    age_fairness = pd.DataFrame({
        "Age Group": [
            "Under 30",
            "30–44",
            "45–59",
            "60+"
        ],
        "Customers": [
            1038,
            3801,
            1239,
            100
        ],
        "Selection Rate (%)": [
            23.41,
            17.23,
            21.31,
            74.00
        ]
    })

    st.dataframe(
        age_fairness,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The 60+ category contains only 100 validation "
        "observations. Small sample sizes limit "
        "the reliability of subgroup comparisons."
    )

    st.divider()

    st.subheader("Age-Group Selection Comparison")

    fig = px.bar(
        age_fairness,
        x="Age Group",
        y="Selection Rate (%)",
        text="Selection Rate (%)",
        title="Outreach Selection Rate by Age Group"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.add_hline(
        y=20,
        line_dash="dash",
        line_color="gray",
        annotation_text="Overall Capacity: 20%"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Occupation-Level Observations")

    st.markdown("""
    The validation analysis also revealed differences
    in model selection rates across occupations.

    Examples include:

    - Students: approximately 66.04% selected.
    - Retired customers: approximately 67.97% selected.
    - Blue-collar customers: approximately 12.48% selected.

    These findings require additional analysis of
    sample sizes, observed outcomes, and the impact
    of the model's targeting decisions.
    """)

    st.divider()

    st.subheader("Responsible Use and Limitations")

    st.warning(
        "Selection-rate differences do not automatically "
        "establish unlawful discrimination or unfairness. "
        "However, they warrant further evaluation, "
        "particularly in financial-product marketing."
    )

    st.markdown("""
    ### Model Limitations

    - Historical Portuguese banking data (2008–2010).
    - Significant temporal distribution shift.
    - Final test conversion lift below 1.50×.
    - Deterioration in probability calibration.
    - No reliable unique customer identifiers.
    - Prediction-time feature availability assumptions.
    - Historical associations rather than causal effects.
    - Potential age- and occupation-related disparities.

    ### Responsible Deployment Recommendation

    The model is an educational decision-support
    prototype and should not be deployed for
    operational financial marketing.

    Additional evaluation, privacy and compliance
    review, and prospective validation would be
    required before any future pilot.
    """)


# ============================================================
# 6. FOOTER
# ============================================================

st.divider()

st.caption(
    "Flatiron School — Data Analytics Capstone Project 2 | "
    "UCI Bank Marketing Dataset | "
    "Portuguese Banking Campaigns, 2008–2010"
)

st.caption(
    "Educational machine learning demonstration. "
    "No live customer predictions. "
    "No operational deployment recommendation."
)
