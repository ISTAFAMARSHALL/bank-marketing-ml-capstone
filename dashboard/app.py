
# ============================================================
# BANK MARKETING ML CAPSTONE
# Instructor-Aligned Streamlit Dashboard
# ============================================================

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Bank Marketing ML Capstone",
    page_icon="📊",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
CAPACITY_FILE = ROOT / "validation_capacity_results.csv"

REPO_URL = (
    "https://github.com/ISTAFAMARSHALL/"
    "bank-marketing-ml-capstone"
)

SELECTED_MODEL = "Tuned Logistic Regression"

TRAIN_RATE = 0.0557
VAL_RATE = 658 / 6178
TEST_RATE = 2376 / 6179

VAL_LIFT = 1.7319621093634727
TEST_LIFT = 0.6690836357098493
ACCEPTANCE_TARGET = 1.50


# ------------------------------------------------------------
# Shared functions
# ------------------------------------------------------------

@st.cache_data
def load_capacity_data():
    if CAPACITY_FILE.exists():
        return pd.read_csv(CAPACITY_FILE)
    return None


def show_figure(filename, caption=None):
    path = FIGURES / filename

    if path.exists():
        st.image(str(path), use_container_width=True)

        if caption:
            st.caption(caption)
    else:
        st.info(f"Chart not found: {filename}")


def show_limitations():
    st.warning(
        "These findings describe retrospective historical "
        "targeting, not causal effects or a live banking "
        "prediction system. The selected model failed "
        "the final 1.50× lift acceptance criterion."
    )


capacity_data = load_capacity_data()


# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.title("📊 ML Capstone")
    st.caption("Flatiron School — Capstone Project 2")

    st.markdown("### Model")
    st.write(SELECTED_MODEL)

    st.metric("Validation Lift", "1.73×")
    st.metric("Final Test Lift", "0.67×")

    st.caption("Acceptance target: 1.50×")

    st.divider()

    st.link_button(
        "GitHub Repository",
        REPO_URL,
        use_container_width=True
    )

    st.caption(
        "UCI Bank Marketing | Portugal | 2008–2010"
    )


# ------------------------------------------------------------
# Main heading
# ------------------------------------------------------------

st.title("Bank Marketing Subscription Prediction")

st.caption(
    "Predicting term deposit subscriptions using "
    "historical pre-campaign customer information."
)

st.info(
    "Central business question: How many subscribers "
    "can each targeting strategy identify with the "
    "same number of outreach calls?"
)

tabs = st.tabs([
    "Executive Overview",
    "Equal-Call Targeting",
    "Model Performance",
    "Exploratory Analysis",
    "Explainability & Fairness",
    "Business Impact"
])

tab1, tab2, tab3, tab4, tab5, tab6 = tabs


# ============================================================
# TAB 1 — EXECUTIVE OVERVIEW
# ============================================================

with tab1:
    st.header("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", "41,188")
    c2.metric("Models Compared", "3")
    c3.metric("Validation Lift", "1.73×")
    c4.metric("Final Test Lift", "0.67×")

    st.markdown("""
    ### Business Objective

    Rank customers before a new marketing campaign
    begins, using information available before outreach.

    The project compares random selection, a simple
    prior-success rule, and three classifiers at
    identical outreach capacity.

    **Selected model:** Tuned Logistic Regression,
    selected on validation data only.

    **Final finding:** The model identified 318
    subscribers with 1,236 test calls, compared with
    845 subscribers for the simple prior-success rule.

    The model is not recommended for deployment.
    """)

    prevalence = pd.DataFrame({
        "Partition": ["Training", "Validation", "Test"],
        "Subscription Rate (%)": [
            TRAIN_RATE * 100,
            VAL_RATE * 100,
            TEST_RATE * 100
        ]
    })

    fig = px.bar(
        prevalence,
        x="Partition",
        y="Subscription Rate (%)",
        text="Subscription Rate (%)",
        title="Temporal Subscription Prevalence"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "The historical subscription rate increases "
        "from 5.57% in training to 38.45% on the "
        "final test partition, indicating a major "
        "challenge for temporal generalization."
    )


# ============================================================
# TAB 2 — EQUAL-CALL TARGETING
# ============================================================

with tab2:
    st.header("Equal-Call Targeting Comparison")

    st.write(
        "Compare strategies on exactly the same "
        "6,178 validation records, using the same "
        "outreach capacity for every strategy."
    )

    if capacity_data is None:
        st.error(
            "Missing validation_capacity_results.csv. "
            "Upload it to the GitHub repository root."
        )

    else:
        required_columns = {
            "Strategy",
            "Capacity",
            "Calls",
            "Subscribers_Found",
            "Precision_at_Capacity",
            "Lift",
            "Capture_Rate"
        }

        if not required_columns.issubset(
            capacity_data.columns
        ):
            st.error(
                "The dashboard CSV is missing "
                "required columns."
            )

        else:
            outreach_pct = st.slider(
                "Available outreach capacity (%)",
                min_value=5,
                max_value=100,
                value=20,
                step=5
            )

            selected_capacity = outreach_pct / 100

            comparison = capacity_data.loc[
                (
                    capacity_data["Capacity"]
                    - selected_capacity
                ).abs() < 0.000001
            ].copy()

            comparison = comparison.sort_values(
                "Subscribers_Found",
                ascending=False
            )

            if comparison.empty:
                st.error(
                    "No results were found for "
                    "the selected capacity."
                )
            else:
                calls = int(comparison["Calls"].iloc[0])

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Capacity",
                    f"{outreach_pct}%"
                )

                c2.metric(
                    "Calls per Strategy",
                    f"{calls:,}"
                )

                c3.metric(
                    "Validation Base Rate",
                    f"{VAL_RATE:.2%}"
                )

                shown = comparison.rename(columns={
                    "Strategy": "Strategy",
                    "Calls": "Calls",
                    "Subscribers_Found":
                        "Subscribers Found",
                    "Precision_at_Capacity":
                        "Precision",
                    "Lift": "Lift",
                    "Capture_Rate":
                        "Subscriber Capture Rate"
                })

                st.dataframe(
                    shown[
                        [
                            "Strategy",
                            "Calls",
                            "Subscribers Found",
                            "Precision",
                            "Lift",
                            "Subscriber Capture Rate"
                        ]
                    ],
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Precision": st.column_config.NumberColumn(
                            "Precision",
                            format="percent"
                        ),
                        "Lift": st.column_config.NumberColumn(
                            "Lift",
                            format="%.3f"
                        ),
                        "Subscriber Capture Rate": st.column_config.NumberColumn(
                            "Subscriber Capture Rate",
                            format="percent"
                        )
                    }
                )

                st.caption(
                    "Precision measures the subscription rate among "
                    "selected customers. Subscriber Capture Rate measures "
                    "the percentage of all validation subscribers "
                    "identified by each strategy."
                )

                fig = px.bar(
                    comparison,
                    x="Strategy",
                    y="Subscribers_Found",
                    text="Subscribers_Found",
                    title=(
                        "Subscribers Found With "
                        f"{calls:,} Calls"
                    )
                )

                fig.update_layout(
                    xaxis_title="Targeting Strategy",
                    yaxis_title="Subscribers Found",
                    xaxis_tickangle=-20
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.caption(
                    "Random Selection uses a single "
                    "seeded draw. The selected model "
                    "appears separately from the three "
                    "original classifiers."
                )

    with st.expander(
        "View Original Five-Strategy Comparison",
        expanded=False
    ):
        st.caption(
            "This figure compares the original three "
            "machine learning classifiers against random "
            "selection and the prior-success rule. "
            "The tuned selected model is included in "
            "the interactive comparison above."
        )
    
        show_figure("targeting_comparison.png")

    st.info(
        "Model selection used validation results only. "
        "Changing the slider explores historical "
        "capacity trade-offs; it does not rerun "
        "model selection."
    )


# ============================================================
# TAB 3 — MODEL PERFORMANCE
# ============================================================

with tab3:
    st.header("Validation vs. Final Test")

    metrics = pd.DataFrame({
        "Metric": [
            "Average Precision",
            "ROC-AUC",
            "Precision@20%",
            "Lift@20%",
            "Brier Score"
        ],
        "Validation": [
            0.1770,
            0.6185,
            228 / 1236,
            VAL_LIFT,
            0.0998
        ],
        "Final Test": [
            0.3614,
            0.4443,
            318 / 1236,
            TEST_LIFT,
            0.3151
        ]
    })

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

    lift_df = pd.DataFrame({
        "Period": ["Validation", "Final Test"],
        "Conversion Lift": [VAL_LIFT, TEST_LIFT]
    })

    fig = px.bar(
        lift_df,
        x="Period",
        y="Conversion Lift",
        text="Conversion Lift",
        title="Selected Model: Lift@20%"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}×",
        textposition="outside"
    )

    fig.add_hline(
        y=ACCEPTANCE_TARGET,
        line_dash="dash",
        annotation_text="Target 1.50×"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Precision-Recall Curves")

    left, right = st.columns(2)

    with left:
        st.write("Validation — Selected Model")
        show_figure(
            "selected_model_validation_pr_curve.png",
            "Precision-recall curve for the validation-selected "
            "Tuned Logistic Regression model."
        )

    with right:
        st.write("Final Test")
        show_figure("final_test_pr_curve.png")

    st.subheader("Calibration")

    left, right = st.columns(2)

    with left:
        show_figure("tuned_logistic_calibration.png")

    with right:
        show_figure("final_test_calibration.png")

    st.warning(
        "On the final test set, mean predicted "
        "probability was 12.44%, while observed "
        "subscription prevalence was 38.45%. "
        "The model substantially underestimated "
        "the positive outcome rate."
    )

    st.subheader("Final Test Business Comparison")

    test_business = pd.DataFrame({
        "Strategy": [
            "Random Selection",
            "Prior-Success Rule",
            SELECTED_MODEL
        ],
        "Calls": [1236, 1236, 1236],
        "Subscribers Found": [491, 845, 318],
        "Lift": [1.0331, 1.7779, TEST_LIFT]
    })

    st.dataframe(
        test_business,
        hide_index=True,
        use_container_width=True
    )

    show_figure("final_business_comparison.png")

    show_limitations()


# ============================================================
# TAB 4 — EXPLORATORY DATA ANALYSIS
# ============================================================

with tab4:
    st.header("Exploratory Data Analysis")

    st.write(
        "Historical customer, campaign, and "
        "economic trends before feature exclusion."
    )

    st.subheader("Outcome Distribution")
    show_figure("target_distribution.png")

    st.subheader("Customer Characteristics")

    left, right = st.columns(2)

    with left:
        show_figure("age_by_subscription.png")
        show_figure("conversion_by_job.png")

    with right:
        show_figure("conversion_by_education.png")

    st.subheader("Campaign History")

    left, right = st.columns(2)

    with left:
        show_figure("previous_campaign_outcome.png")

    with right:
        show_figure("campaign_contact_frequency.png")

    st.subheader("Economic and Temporal Trends")
    show_figure("numeric_correlation_heatmap.png")

    left, right = st.columns(2)

    with left:
        show_figure("subscription_by_month.png")

    with right:
        show_figure("chronological_conversion_trend.png")

    st.caption(
        "EDA may describe excluded campaign features. "
        "Those features are not supplied to the "
        "pre-campaign predictive model."
    )


# ============================================================
# TAB 5 — EXPLAINABILITY AND FAIRNESS
# ============================================================

with tab5:
    st.info(
    "**Selection Rate** measures the percentage "
    "of customers within a subgroup who were "
    "selected for outreach.\n\n"
    "**Precision Among Selected** measures the "
    "percentage of selected customers in that "
    "subgroup who actually subscribed.\n\n"
    "A higher selection rate does not necessarily "
    "indicate greater prediction accuracy."
    )
    
    st.header("Explainability and Fairness")

    st.subheader("Permutation Feature Importance")

    show_figure("permutation_importance.png")

    st.caption(
        "Feature importance was calculated on "
        "validation data; it reflects predictive "
        "association, not causal effects."
    )

    st.subheader("Age Group Analysis")

    age = pd.DataFrame({
        "Age Group": [
            "Under 30", "30–44", "45–59", "60+"
        ],
        "Records": [1038, 3801, 1239, 100],
        "Selected": [508, 617, 62, 49],
        "Subscribers Found": [97, 100, 14, 17]
    })

    age["Selection Rate (%)"] = (
        age["Selected"] / age["Records"] * 100
    )

    age["Precision (%)"] = (
        age["Subscribers Found"]
        / age["Selected"] * 100
    )

    st.dataframe(
        age.round(2),
        hide_index=True,
        use_container_width=True
        st.caption(
            "Example interpretation: A 50% selection rate "
            "means the model selected half of the customers "
            "in that age group for outreach. A 20% precision "
            "rate means one out of five selected customers "
            "in that group actually subscribed. These "
            "measure different aspects of model behavior."
        )
    )

    show_figure("fairness_age_selection.png")

    st.subheader("Occupation Group Analysis")

    job = pd.DataFrame({
        "Occupation": [
            "admin.", "blue-collar", "entrepreneur",
            "housemaid", "management", "retired",
            "self-employed", "services", "student",
            "technician", "unemployed", "unknown"
        ],
        "Records": [
            1362, 2003, 226, 69, 400, 128,
            175, 771, 159, 786, 80, 19
        ],
        "Selected": [
            422, 164, 31, 2, 109, 69,
            64, 59, 119, 185, 8, 4
        ],
        "Subscribers Found": [
            84, 25, 7, 0, 15, 19,
            7, 8, 25, 33, 4, 1
        ]
    })

    job["Selection Rate (%)"] = (
        job["Selected"] / job["Records"] * 100
    )

    job["Precision (%)"] = (
        job["Subscribers Found"]
        / job["Selected"] * 100
    )

    st.dataframe(
        job.round(2),
        hide_index=True,
        use_container_width=True
        st.markdown("### Interpreting Subgroup Differences")
    
        st.write(
            "Different selection rates reveal how outreach "
            "opportunities are distributed across groups. "
            "Precision indicates how often selected customers "
            "actually subscribed within each group."
        )
    
        st.write(
            "A group may receive more outreach opportunities "
            "without achieving higher precision. Conversely, "
            "a group with a low selection rate may still "
            "contain customers with strong subscription outcomes."
        )
    
        st.caption(
            "Subgroup comparisons are descriptive and depend "
            "on the number of records and selected customers. "
            "Small groups require especially careful interpretation."
        )
    )

    st.warning(
        "Some groups have small samples or very "
        "few selected records. Differences in "
        "selection and precision warrant further "
        "investigation and do not by themselves "
        "establish unlawful discrimination."
    )


# ============================================================
# TAB 6 — BUSINESS IMPACT
# ============================================================

with tab6:
    st.header("Illustrative Business Impact")

    st.write(
        "Explore hypothetical cost and value assumptions "
        "using the selected model's historical validation "
        "rate at 20% capacity."
    )

    contacts = st.slider(
        "Hypothetical number of calls",
        100, 5000, 1000, 100
    )

    c1, c2 = st.columns(2)

    with c1:
        cost = st.number_input(
            "Cost per call ($)",
            min_value=0.0,
            value=5.0
        )

    with c2:
        value = st.number_input(
            "Value per subscription ($)",
            min_value=0.0,
            value=100.0
        )

    validation_model_rate = 228 / 1236

    baseline_subs = contacts * VAL_RATE
    modeled_subs = contacts * validation_model_rate

    cost_total = contacts * cost

    baseline_net = (
        baseline_subs * value - cost_total
    )

    modeled_net = (
        modeled_subs * value - cost_total
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Expected at Validation Average",
        f"{baseline_subs:.1f}"
    )

    c2.metric(
        "Modeled at Top-20% Rate",
        f"{modeled_subs:.1f}"
    )

    c3.metric(
        "Illustrative Net Difference",
        f"${modeled_net - baseline_net:,.2f}"
    )

    st.caption(
        "This illustrative calculation assumes enough "
        "eligible customers to sustain the observed "
        "top-20% validation rate. Values and costs are "
        "hypothetical. It is not a causal revenue estimate."
    )

    st.error(
        "Final holdout warning: the selected model "
        "achieved only 0.67× lift in the test period. "
        "The validation scenario should not be used "
        "as a forecast of future financial benefit."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Source: UCI Bank Marketing, Portuguese banking "
    "campaigns (2008–2010). Research prototype only."
)
