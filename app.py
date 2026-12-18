
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
from pathlib import Path
from xgboost import XGBRegressor

# Page configuration
st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_model"
DATA_DIR = BASE_DIR / "data"

# Load model and configuration files
@st.cache_resource
def load_model():
    preprocessor = joblib.load(
        MODEL_DIR / "preprocessor.pkl"
    )

    model = XGBRegressor()
    model.load_model(
        str(MODEL_DIR / "xgboost_model.json")
    )

    return preprocessor, model


@st.cache_data
def load_json(filename):
    with open(
        MODEL_DIR / filename,
        encoding="utf-8"
    ) as file:
        return json.load(file)


preprocessor, model = load_model()
config = load_json("model_config.json")
options = load_json("dropdown_options.json")

# Application styling
st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C2E;
}

[data-testid="stMetric"] {
    background-color: #162235;
    border: 1px solid #26364D;
    padding: 20px;
    border-radius: 15px;
}

.hero {
    background: linear-gradient(
        120deg, #142B50, #111827
    );
    padding: 45px;
    border-radius: 20px;
    border: 1px solid #28446B;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    color: #FFFFFF;
}

.hero p {
    font-size: 18px;
    color: #CBD5E1;
}

.feature-card {
    background-color: #162235;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #26364D;
    min-height: 170px;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(
        120deg, #123C32, #10251F
    );
    border: 1px solid #22C55E;
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
}

.result-card h1 {
    color: #4ADE80;
    font-size: 45px;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# Sidebar navigation
st.sidebar.title("🚘 AutoValue AI")

st.sidebar.caption(
    "Intelligent Vehicle Valuation"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Price Prediction",
        "Data Analytics",
        "Model Performance",
        "About Project"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.success("Model Ready")

st.sidebar.caption(
    "Powered by XGBoost"
)

st.sidebar.caption(
    "Developed by Martina Ayman"
)


# HOME PAGE
if page == "Home":

    st.markdown("""
    <div class="hero">
        <p style="color:#60A5FA;">
            AI-POWERED VEHICLE VALUATION
        </p>
        <h1>Discover Your Car's Estimated Value.</h1>
        <p>
            An intelligent machine learning system
            for used car price prediction.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Vehicles Analyzed", "6,926")
    c2.metric("Car Brands", "32")
    c3.metric("Car Models", "207")
    c4.metric("Model R² Score", "90.8%")

    st.divider()

    st.subheader("Explore AutoValue AI")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="feature-card">
            <h3>🚘 Price Prediction</h3>
            <p>
                Estimate used car prices using
                vehicle specifications.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>📊 Data Analytics</h3>
            <p>
                Explore vehicle characteristics
                and historical market trends.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 Model Performance</h3>
            <p>
                Compare regression algorithms
                and evaluation metrics.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-card">
            <h3>ℹ️ About Project</h3>
            <p>
                Learn about the dataset,
                methodology and project limitations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Select a page from the sidebar to get started."
    )

    st.caption(
        "Predictions are based on historical Indian "
        "used car data and are expressed in INR."
    )


# PRICE PREDICTION PAGE
elif page == "Price Prediction":

    st.title("🚘 Car Price Prediction")

    st.write(
        "Enter your vehicle specifications "
        "to estimate its selling price."
    )

    st.info(
        "This model uses historical data with "
        "2020 as the reference year."
    )

    st.subheader("Vehicle Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        brand = st.selectbox(
            "Car Brand",
            options["brand"]
        )

        brand_models = options.get(
            "brand_models", {}
        )

        available_models = brand_models.get(
            brand,
            options["car_model"]
        )

        car_model = st.selectbox(
            "Car Model",
            available_models
        )

        year = st.number_input(
            "Manufacturing Year",
            min_value=int(config["min_year"]),
            max_value=int(config["max_year"]),
            value=2015,
            step=1
        )

    with c2:
        fuel = st.selectbox(
            "Fuel Type",
            options["fuel"]
        )

        transmission = st.selectbox(
            "Transmission",
            options["transmission"]
        )

        owner = st.selectbox(
            "Ownership",
            options["owner"]
        )

    with c3:
        seller_type = st.selectbox(
            "Seller Type",
            options["seller_type"]
        )

        seats = st.number_input(
            "Number of Seats",
            min_value=2,
            max_value=14,
            value=5,
            step=1
        )

        km_driven = st.number_input(
            "Kilometers Driven",
            min_value=0,
            value=80000,
            step=1000
        )

    st.divider()

    st.subheader("Technical Specifications")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        engine = st.number_input(
            "Engine (CC)",
            min_value=1.0,
            value=1500.0,
            step=100.0
        )

    with c2:
        max_power = st.number_input(
            "Maximum Power (BHP)",
            min_value=1.0,
            value=100.0,
            step=5.0
        )

    with c3:
        mileage = st.number_input(
            "Mileage",
            min_value=0.1,
            value=18.0,
            step=0.5
        )

    with c4:
        mileage_unit = st.selectbox(
            "Mileage Unit",
            options["mileage_unit"]
        )

    car_age = int(config["reference_year"]) - year

    if st.button(
        "Predict Car Price",
        type="primary"
    ):

        car = pd.DataFrame([{
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": float(seats),
            "brand": brand,
            "mileage_unit": mileage_unit,
            "car_model": car_model,
            "car_age": car_age
        }])

        car = car[config["features"]]

        transformed_car = preprocessor.transform(car)

        prediction = float(
            model.predict(transformed_car)[0]
        )

        if prediction <= 0:
            st.warning(
                "The model could not produce "
                "a valid positive price estimate."
            )

        else:
            st.session_state["prediction_result"] = {
                "car": car,
                "price": prediction,
                "name": f"{brand} {car_model}",
                "year": year
            }

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        st.markdown(f"""
        <div class="result-card">
            <h3>Estimated Selling Price</h3>
            <p>{result['name']} | {result['year']}</p>
            <h1>₹ {result['price']:,.2f}</h1>
            <p>Indian Rupees (INR)</p>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "Result from the last submitted vehicle. "
            "Submit again after changing specifications."
        )

        st.warning(
            "This prediction is an estimate based "
            "on historical data, not a guaranteed "
            "current market price."
        )

        result_df = result["car"].copy()

        result_df["manufacturing_year"] = result["year"]

        result_df["predicted_price_INR"] = result["price"]

        st.download_button(
            "Download Prediction Report",
            data=result_df.to_csv(index=False),
            file_name="car_price_prediction.csv",
            mime="text/csv"
        )


# DATA ANALYTICS PAGE
elif page == "Data Analytics":

    st.title("📊 Data Analytics")

    c1, c2, c3 = st.columns(3)

    c1.metric("Original Records", "8,128")
    c2.metric("Cleaned Records", "6,926")
    c3.metric("Removed Duplicates", "1,202")

    data_path = DATA_DIR / "cleaned_car_data.csv"

    if data_path.exists():

        df = pd.read_csv(data_path)

        st.subheader("Selling Price Distribution")

        fig = px.histogram(
            df,
            x="selling_price",
            nbins=50,
            template="plotly_dark",
            color_discrete_sequence=["#3B82F6"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        c1, c2 = st.columns(2)

        with c1:

            brand_counts = (
                df["brand"]
                .value_counts()
                .head(10)
                .reset_index()
            )

            brand_counts.columns = [
                "Brand", "Vehicles"
            ]

            fig = px.bar(
                brand_counts,
                x="Brand",
                y="Vehicles",
                title="Top 10 Car Brands",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with c2:

            fig = px.pie(
                df,
                names="fuel",
                title="Fuel Type Distribution",
                hole=0.4,
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        fig = px.scatter(
            df,
            x="car_age",
            y="selling_price",
            color="fuel",
            title="Car Age vs Selling Price",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(100),
            use_container_width=True
        )

    else:
        st.info(
            "The analytics dataset will be "
            "added in the next setup step."
        )


# MODEL PERFORMANCE PAGE
elif page == "Model Performance":

    st.title("🧠 Model Performance")

    st.write(
        "Evaluation and comparison of the "
        "machine learning models."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test R² Score", "0.9080")
    c2.metric("MAE", "₹69,120")
    c3.metric("RMSE", "₹142,064")
    c4.metric("MAPE", "16.70%")

    st.divider()

    comparison = pd.read_csv(
        MODEL_DIR / "model_comparison.csv"
    )

    st.subheader("Validation Model Comparison")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    if (
        "Model" in comparison.columns
        and "R2 Score" in comparison.columns
    ):

        fig = px.bar(
            comparison,
            x="Model",
            y="R2 Score",
            color="Model",
            text_auto=".4f",
            template="plotly_dark"
        )

        fig.update_layout(
            showlegend=False,
            yaxis_range=[0, 1]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Final Testing Results")

    test_results = pd.read_csv(
        MODEL_DIR / "test_results.csv"
    )

    st.dataframe(
        test_results,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Feature Importance")

    importance = pd.read_csv(
        MODEL_DIR / "feature_importance.csv"
    )

    if len(importance.columns) >= 2:

        feature_col = importance.columns[0]
        importance_col = importance.columns[1]

        importance = importance.sort_values(
            importance_col,
            ascending=True
        )

        fig = px.bar(
            importance,
            x=importance_col,
            y=feature_col,
            orientation="h",
            template="plotly_dark",
            color_discrete_sequence=["#60A5FA"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.success(
        "Selected Model: Baseline XGBoost Regressor"
    )

    st.caption(
        "Feature importance represents the model's "
        "use of features, not causal effects on price."
    )


# ABOUT PROJECT PAGE
elif page == "About Project":

    st.title("ℹ️ About AutoValue AI")

    st.subheader("Project Overview")

    st.write("""
    AutoValue AI is a machine learning application
    developed to estimate used car selling prices
    based on vehicle specifications.

    The project covers data analysis, preprocessing,
    feature engineering, model training, evaluation
    and deployment.
    """)

    st.subheader("Dataset")

    st.write("""
    The project uses historical used car data
    from the Vehicle Dataset from CarDekho.

    After removing duplicates, 6,926 records
    were retained for the project.
    """)

    st.markdown(
        "[View Dataset on Kaggle]"
        "(https://www.kaggle.com/datasets/"
        "nehalbirla/vehicle-dataset-from-cardekho)"
    )

    st.subheader("Machine Learning Models")

    st.markdown("""
    - Linear Regression
    - Decision Tree Regressor
    - Random Forest Regressor
    - XGBoost Regressor
    """)

    st.subheader("Project Limitations")

    st.markdown("""
    - The dataset represents the Indian used car market.
    - The data is historical, with 2020 as the reference year.
    - Some luxury vehicles produce large prediction errors.
    - Vehicle condition and accident history are unavailable.
    - Simplified brand and model extraction may be inaccurate.
    - The model shows some degree of overfitting.
    - Predictions are estimates, not guaranteed market prices.
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Plotly
    - Joblib
    """)

    st.divider()

    st.subheader("Developer")

    st.write("Martina Ayman")
    st.write("Route AI & Machine Learning Final Project")


# Footer
st.divider()

st.caption(
    "AutoValue AI | Machine Learning Final Project "
    "| Developed by Martina Ayman"
)
