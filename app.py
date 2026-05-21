import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import load_uploaded_file, generate_sample_retail_data
from src.preprocessing import clean_retail_data, build_kpi_summary
from src.sql_analytics import get_sql_reports
from src.features import prepare_forecasting_data, aggregate_daily_demand
from src.forecasting import train_xgboost_forecaster, forecast_future, train_svm_demand_classifier
from src.anomaly import detect_sales_anomalies
from src.clustering import segment_customers
from src.association_rules import build_market_basket_rules
from src.explainability import get_shap_explanation
from src.recommendations import build_business_recommendations
from src.lstm_module import run_lstm_forecast


st.set_page_config(
    page_title="Retail Demand & Anomaly Intelligence",
    page_icon="🛒",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0px;
    }
    .subtitle {
        color: #475569;
        font-size: 16px;
        margin-top: 4px;
        margin-bottom: 24px;
    }
    .section-title {
        font-size: 23px;
        font-weight: 750;
        color: #0F172A;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Retail Demand Forecasting & Anomaly Intelligence System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Forecast demand, detect abnormal sales, segment customers, discover product associations, and explain ML outputs for retail decision-making.</div>',
    unsafe_allow_html=True,
)


if "data_ready" not in st.session_state:
    st.session_state.data_ready = False

if "model_ready" not in st.session_state:
    st.session_state.model_ready = False


with st.sidebar:
    st.header("Configuration")
    target = st.selectbox("Forecast Target", ["Revenue", "Quantity"])
    forecast_days = st.slider("Forecast Days", 7, 60, 14, 1)
    anomaly_contamination = st.slider("Anomaly Sensitivity", 0.01, 0.10, 0.03, 0.01)
    n_clusters = st.slider("Customer Segments", 2, 6, 4, 1)
    st.caption("Upload UCI Online Retail data or use built-in sample data for demo.")


uploaded_file = st.file_uploader(
    "Upload Online Retail CSV/XLSX file",
    type=["csv", "xlsx", "xls"],
)

col_load1, col_load2 = st.columns([1, 2])

with col_load1:
    use_sample = st.button("Use Sample Retail Data", type="secondary")

with col_load2:
    analyze_clicked = st.button("Analyze Retail Data", type="primary")


try:
    if use_sample:
        raw_df = generate_sample_retail_data()
        clean_df = clean_retail_data(raw_df)
        st.session_state.raw_df = raw_df
        st.session_state.clean_df = clean_df
        st.session_state.kpis = build_kpi_summary(clean_df)
        st.session_state.sql_reports = get_sql_reports(clean_df)
        st.session_state.data_ready = True
        st.session_state.model_ready = False
        st.success("Sample retail data loaded and analyzed successfully.")

    if analyze_clicked:
        if uploaded_file is None:
            st.warning("Please upload a CSV/XLSX file or click Use Sample Retail Data.")
        else:
            raw_df = load_uploaded_file(uploaded_file)
            clean_df = clean_retail_data(raw_df)
            st.session_state.raw_df = raw_df
            st.session_state.clean_df = clean_df
            st.session_state.kpis = build_kpi_summary(clean_df)
            st.session_state.sql_reports = get_sql_reports(clean_df)
            st.session_state.data_ready = True
            st.session_state.model_ready = False
            st.success("Retail data uploaded, cleaned, and analyzed successfully.")

except Exception as e:
    st.error(f"Data processing failed: {e}")


if st.session_state.data_ready:
    df = st.session_state.clean_df
    kpis = st.session_state.kpis

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Revenue", f"{kpis['Total Revenue']:,.0f}")
    k2.metric("Orders", f"{kpis['Total Orders']:,}")
    k3.metric("Customers", f"{kpis['Total Customers']:,}")
    k4.metric("Products", f"{kpis['Total Products']:,}")
    k5.metric("Avg Order Value", f"{kpis['Average Order Value']:,.2f}")

    st.divider()

    pages = [
        "Retail Overview",
        "SQL Analytics",
        "Demand Forecasting",
        "Anomaly Detection",
        "Customer Segmentation",
        "Market Basket",
        "Explainability",
        "Deep Learning LSTM",
        "Business Recommendations",
    ]

    page = st.radio("Navigation", pages, horizontal=True, label_visibility="collapsed")
    st.divider()

    if page == "Retail Overview":
        st.markdown('<div class="section-title">Retail Overview</div>', unsafe_allow_html=True)

        daily = aggregate_daily_demand(df)
        fig = px.line(daily, x="Date", y="Revenue", title="Daily Revenue Trend")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top Products by Revenue")
            st.dataframe(st.session_state.sql_reports["Top Products"], use_container_width=True)
        with c2:
            st.subheader("Revenue by Country")
            st.dataframe(st.session_state.sql_reports["Country Revenue"], use_container_width=True)

        with st.expander("Preview Cleaned Data"):
            st.dataframe(df.head(100), use_container_width=True)

    elif page == "SQL Analytics":
        st.markdown('<div class="section-title">SQL Analytics</div>', unsafe_allow_html=True)
        st.write("DuckDB SQL is used to aggregate retail sales, product demand, customer value, and country-level performance.")

        for name, report in st.session_state.sql_reports.items():
            st.subheader(name)
            st.dataframe(report, use_container_width=True)

    elif page == "Demand Forecasting":
        st.markdown('<div class="section-title">Demand Forecasting using XGBoost + SVM</div>', unsafe_allow_html=True)
        st.write("This module forecasts future demand and classifies high-demand days.")

        if st.button("Train Forecasting Models", type="primary"):
            with st.spinner("Training XGBoost forecaster and SVM classifier..."):
                daily, supervised, X, y, feature_cols = prepare_forecasting_data(df, target=target)
                model, metrics, preds, y_test = train_xgboost_forecaster(X, y)
                future_df = forecast_future(model, daily, target, feature_cols, days=forecast_days)
                svm_model, svm_metrics, svm_report_df = train_svm_demand_classifier(X, y)

                st.session_state.daily = daily
                st.session_state.supervised = supervised
                st.session_state.forecast_X = X
                st.session_state.forecast_y = y
                st.session_state.feature_cols = feature_cols
                st.session_state.forecast_model = model
                st.session_state.forecast_metrics = metrics
                st.session_state.future_df = future_df
                st.session_state.svm_metrics = svm_metrics
                st.session_state.svm_report_df = svm_report_df
                st.session_state.model_ready = True

        if st.session_state.get("model_ready", False):
            st.subheader("Forecasting Metrics")
            st.dataframe(pd.DataFrame([st.session_state.forecast_metrics]), use_container_width=True)

            st.info("The forecasting model uses a time-based 80/20 split without shuffling to avoid future data leakage.")

            st.subheader("SVM High-Demand Classification Metrics")
            st.dataframe(pd.DataFrame([st.session_state.svm_metrics]), use_container_width=True)

            st.subheader("SVM Classification Report")
            st.dataframe(st.session_state.svm_report_df, use_container_width=True)

            st.subheader("Future Forecast")
            st.dataframe(st.session_state.future_df, use_container_width=True)

            fig = px.line(
                st.session_state.future_df,
                x="Date",
                y=f"Forecasted_{target}",
                title=f"Future {target} Forecast",
            )
            st.plotly_chart(fig, use_container_width=True)

    elif page == "Anomaly Detection":
        st.markdown('<div class="section-title">Anomaly Detection using Isolation Forest</div>', unsafe_allow_html=True)

        anomaly_df = detect_sales_anomalies(df, contamination=anomaly_contamination)
        st.session_state.anomaly_df = anomaly_df

        fig = px.scatter(
            anomaly_df,
            x="Date",
            y="Revenue",
            color="IsAnomaly",
            title="Sales Anomaly Detection",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detected Anomalies")
        st.dataframe(anomaly_df[anomaly_df["IsAnomaly"] == "Anomaly"], use_container_width=True)

    elif page == "Customer Segmentation":
        st.markdown('<div class="section-title">Customer Segmentation using K-Means</div>', unsafe_allow_html=True)

        segment_df = segment_customers(df, n_clusters=n_clusters)
        st.session_state.segment_df = segment_df

        st.dataframe(segment_df, use_container_width=True)

        fig = px.scatter(
            segment_df,
            x="Frequency",
            y="Monetary",
            color="Segment",
            size="Recency",
            title="Customer Segments based on RFM",
        )
        st.plotly_chart(fig, use_container_width=True)

    elif page == "Market Basket":
        st.markdown('<div class="section-title">Association Rule Mining / Market Basket Analysis</div>', unsafe_allow_html=True)
        st.write("This module identifies products that are frequently bought together.")

        min_support = st.slider("Minimum Support", 0.005, 0.10, 0.02, 0.005)
        min_confidence = st.slider("Minimum Confidence", 0.10, 0.80, 0.30, 0.05)

        if st.button("Generate Association Rules", type="primary"):
            with st.spinner("Mining product association rules..."):
                rules_df = build_market_basket_rules(df, min_support=min_support, min_confidence=min_confidence)
                st.session_state.rules_df = rules_df

        if "rules_df" in st.session_state:
            st.dataframe(st.session_state.rules_df, use_container_width=True)

    elif page == "Explainability":
        st.markdown('<div class="section-title">Explainable ML using SHAP / Feature Importance</div>', unsafe_allow_html=True)

        if not st.session_state.get("model_ready", False):
            st.info("Train the forecasting model first in the Demand Forecasting page.")
        else:
            X_sample = st.session_state.forecast_X.tail(80)
            explanation_df, method = get_shap_explanation(
                st.session_state.forecast_model,
                X_sample,
                st.session_state.feature_cols,
            )

            st.write(f"Explanation method used: **{method}**")
            st.dataframe(explanation_df, use_container_width=True)

            value_col = "Importance" if "Importance" in explanation_df.columns else "MeanAbsoluteSHAP"
            fig = px.bar(
                explanation_df.head(15),
                x=value_col,
                y="Feature",
                orientation="h",
                title="Top Model Drivers",
            )
            st.plotly_chart(fig, use_container_width=True)

    elif page == "Deep Learning LSTM":
        st.markdown('<div class="section-title">Optional LSTM Forecasting using TensorFlow / Keras</div>', unsafe_allow_html=True)
        st.write("This module is designed for local full setup. Install requirements-full-local.txt to run TensorFlow/Keras.")

        epochs = st.slider("LSTM Epochs", 1, 20, 5, 1)
        lookback = st.slider("Lookback Window", 7, 30, 14, 1)

        if st.button("Run LSTM Forecasting", type="primary"):
            daily = aggregate_daily_demand(df)
            with st.spinner("Running optional TensorFlow/Keras LSTM module..."):
                lstm_result, lstm_metrics = run_lstm_forecast(daily, target=target, lookback=lookback, epochs=epochs)
                st.session_state.lstm_result = lstm_result
                st.session_state.lstm_metrics = lstm_metrics

        if "lstm_metrics" in st.session_state:
            st.subheader("LSTM Status / Metrics")
            st.dataframe(pd.DataFrame([st.session_state.lstm_metrics]), use_container_width=True)

            if st.session_state.lstm_result is not None:
                st.line_chart(st.session_state.lstm_result)

    elif page == "Business Recommendations":
        st.markdown('<div class="section-title">Business Recommendations</div>', unsafe_allow_html=True)

        recommendations = build_business_recommendations(
            st.session_state.kpis,
            st.session_state.get("anomaly_df"),
            st.session_state.get("segment_df"),
        )

        for rec in recommendations:
            st.write(f"- {rec}")

else:
    st.info("Upload the Online Retail dataset or click Use Sample Retail Data to begin.")
