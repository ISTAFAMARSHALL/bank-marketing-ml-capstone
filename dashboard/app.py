
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Bank Marketing ML Capstone",
    page_icon="📊",
    layout="wide"
)

st.title("Bank Marketing Subscription Prediction")
st.caption(
    "Flatiron School | Machine Learning Modeling "
    "and Pipeline Capstone Project"
)

st.info(
    "Research prototype only. The selected model "
    "did not meet the final 1.50× conversion-lift "
    "acceptance criterion."
)

tab1, tab2, tab3 = st.tabs([
    "Executive Overview",
    "Model Performance",
    "Business Impact"
])

with tab1:
    st.subheader("Executive Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Dataset Records", "41,188")
    c2.metric("Models Compared", "3")
    c3.metric("Final Test ROC-AUC", "0.5985")
    c4.metric("Final Test Lift", "1.20×")

    st.markdown("""
    ### Business Objective

    Predict which banking customers are more likely
    to subscribe to a term deposit before outreach.

    The project compares machine learning classifiers
    using chronological validation and evaluates
    whether model-based prioritization can improve
    marketing efficiency.

    **Selected model:** Unweighted Logistic Regression
    (C = 1.0).

    **Finding:** The model produced useful historical
    ranking signals but failed the predefined final
    business acceptance criterion.
    """)

    prevalence = pd.DataFrame({
        "Period": ["Training", "Validation", "Test"],
        "Subscription Rate (%)": [5.57, 10.65, 38.45]
    })

    fig = px.bar(
        prevalence,
        x="Period",
        y="Subscription Rate (%)",
        title="Subscription Prevalence Across Periods",
        text="Subscription Rate (%)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The substantial change in subscription prevalence "
        "is an important limitation for temporal generalization."
    )

with tab2:
    st.subheader("Validation vs. Final Test")

    performance = pd.DataFrame({
        "Metric": [
            "Average Precision",
            "ROC-AUC",
            "Precision@20%",
            "Lift@20%",
            "Brier Score"
        ],
        "Validation": [
            0.2088, 0.6702, 0.2176, 2.0434, 0.0915
        ],
        "Final Test": [
            0.4535, 0.5985, 0.4604, 1.1972, 0.2712
        ]
    })

    st.dataframe(
        performance,
        hide_index=True,
        use_container_width=True
    )

    lift_data = pd.DataFrame({
        "Period": ["Validation", "Final Test"],
        "Conversion Lift": [2.0434, 1.1972]
    })

    fig = px.bar(
        lift_data,
        x="Period",
        y="Conversion Lift",
        text="Conversion Lift",
        title="Conversion Lift Comparison"
    )

    fig.add_hline(
        y=1.50,
        line_dash="dash",
        annotation_text="Acceptance Target: 1.50×"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.warning(
        "The validation lift exceeded the target, "
        "but the final test lift did not. "
        "The model is not recommended for deployment."
    )

with tab3:
    st.subheader("Illustrative Business Impact")

    st.write(
        "Explore hypothetical outreach scenarios "
        "using observed final test-period rates."
    )

    contacts = st.slider(
        "Planned outreach contacts",
        min_value=100,
        max_value=5000,
        value=1000,
        step=100
    )

    cost_per_contact = st.number_input(
        "Cost per contact ($)",
        min_value=0.0,
        value=5.0,
        step=1.0
    )

    value_per_subscription = st.number_input(
        "Value per subscription ($)",
        min_value=0.0,
        value=100.0,
        step=10.0
    )

    baseline_rate = 0.3845
    model_rate = 0.4604

    baseline_subs = contacts * baseline_rate
    model_subs = contacts * model_rate

    baseline_net = (
        baseline_subs * value_per_subscription
        - contacts * cost_per_contact
    )

    model_net = (
        model_subs * value_per_subscription
        - contacts * cost_per_contact
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Expected Baseline Subscriptions",
        f"{baseline_subs:.0f}"
    )

    c2.metric(
        "Modeled Top-20% Subscriptions",
        f"{model_subs:.0f}"
    )

    c3.metric(
        "Illustrative Net Difference",
        f"${model_net - baseline_net:,.0f}"
    )

    st.caption(
        "These are retrospective scenario estimates, "
        "not observed incremental campaign results. "
        "The model rate assumes the selected contacts "
        "come from the highest-ranked 20% of a "
        "sufficiently large eligible population. "
        "Costs and subscription values are hypothetical."
    )

st.divider()

st.caption(
    "Source: UCI Bank Marketing dataset. "
    "Historical Portuguese banking campaigns, 2008–2010. "
    "Educational demonstration only."
)
