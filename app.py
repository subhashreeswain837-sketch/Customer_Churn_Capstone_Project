import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# TITLE
# ============================================================

st.title("📊 Customer Churn Prediction")
st.subheader("Custom Weighted Logistic Regression")

st.write(
    """
    This application predicts customer churn using a
    Custom Logistic Regression model with class weighting.
    """
)

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    return pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")


df = load_data()

# ============================================================
# CUSTOM WEIGHTED LOGISTIC REGRESSION
# ============================================================

class WeightedLogisticRegression:

    def __init__(
        self,
        learning_rate=0.01,
        iterations=1000,
        class_weights=None
    ):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.class_weights = class_weights
        self.weights = None
        self.bias = None
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape

        self.weights = np.zeros(n_features)
        self.bias = 0

        for i in range(self.iterations):

            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)

            if self.class_weights is not None:
                sample_weights = np.array([
                    self.class_weights[int(label)]
                    for label in y
                ])
            else:
                sample_weights = np.ones(n_samples)

            error = y_pred - y

            dw = (
                np.dot(X.T, error * sample_weights)
                / n_samples
            )

            db = (
                np.sum(error * sample_weights)
                / n_samples
            )

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            epsilon = 1e-15

            y_pred_clip = np.clip(
                y_pred,
                epsilon,
                1 - epsilon
            )

            loss = -np.mean(
                sample_weights * (
                    y * np.log(y_pred_clip)
                    + (1 - y) * np.log(1 - y_pred_clip)
                )
            )

            self.loss_history.append(loss)

    def predict_proba(self, X):

        X = np.asarray(X, dtype=float)

        linear_model = (
            np.dot(X, self.weights)
            + self.bias
        )

        return self.sigmoid(linear_model)

    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (
            probabilities >= threshold
        ).astype(int)


# ============================================================
# PREPROCESSING AND MODEL TRAINING
# ============================================================

@st.cache_resource
def train_model():

    data = df.copy()

    # Remove missing values
    data = data.dropna()

    # Convert TotalCharges to numeric
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"],
            errors="coerce"
        )

    data = data.dropna()

    # Target
    y = (
        data["Churn"]
        .map({
            "No": 0,
            "Yes": 1
        })
        .astype(int)
    )

    # Features
    X = data.drop(
        columns=["Churn"]
    )

    # One-hot encoding
    X_encoded = pd.get_dummies(
        X,
        drop_first=True
    )

    X_encoded = X_encoded.astype(float)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    # Class weights
    total_samples = len(y_train)

    class_counts = np.bincount(
        y_train
    )

    num_classes = len(
        class_counts
    )

    class_weights = (
        total_samples
        / (num_classes * class_counts)
    )

    # Model
    model = WeightedLogisticRegression(
        learning_rate=0.01,
        iterations=1000,
        class_weights=class_weights
    )

    model.fit(
        X_train_scaled,
        y_train.values
    )

    # Predictions
    y_pred = model.predict(
        X_test_scaled
    )

    y_prob = model.predict_proba(
        X_test_scaled
    )

    # Metrics
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    return (
        model,
        scaler,
        X_encoded.columns,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        cm,
        y_test,
        y_pred,
        y_prob,
        class_weights
    )


(
    model,
    scaler,
    feature_columns,
    accuracy,
    precision,
    recall,
    f1,
    roc_auc,
    cm,
    y_test,
    y_pred,
    y_prob,
    class_weights
) = train_model()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "🏠 Home",
        "📊 Dataset",
        "🤖 Model",
        "📈 Performance",
        "🔮 Prediction"
    ]
)


# ============================================================
# HOME
# ============================================================

if page == "🏠 Home":

    st.header("Customer Churn Prediction")

    st.write(
        """
        Customer churn prediction is the process of identifying
        customers who are likely to stop using a service.

        This project uses a Custom Weighted Logistic Regression
        model implemented using NumPy.
        """
    )

    st.info(
        "The model uses class weighting to handle the imbalance "
        "between churned and non-churned customers."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        len(df)
    )

    col2.metric(
        "Features",
        len(feature_columns)
    )

    col3.metric(
        "Model",
        "Custom Logistic Regression"
    )


# ============================================================
# DATASET
# ============================================================

elif page == "📊 Dataset":

    st.header("📊 Dataset Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.subheader("Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.bar_chart(
        churn_counts
    )

    st.subheader("Churn Statistics")

    st.dataframe(
        churn_counts.rename(
            "Count"
        )
    )


# ============================================================
# MODEL
# ============================================================

elif page == "🤖 Model":

    st.header("🤖 Custom Weighted Logistic Regression")

    st.write(
        """
        The model is implemented from scratch using NumPy.

        The model uses:
        """
    )

    st.markdown(
        """
        - Sigmoid activation function
        - Gradient descent
        - Weighted binary cross-entropy loss
        - Class weighting
        - 1,000 training iterations
        - Learning rate of 0.01
        """
    )

    st.subheader("Class Weights")

    class_weight_df = pd.DataFrame({
        "Class": ["No Churn (0)", "Churn (1)"],
        "Weight": class_weights
    })

    st.dataframe(
        class_weight_df,
        use_container_width=True
    )

    st.subheader("Number of Model Features")

    st.write(
        f"The model uses {len(feature_columns)} encoded features."
    )


# ============================================================
# PERFORMANCE
# ============================================================

elif page == "📈 Performance":

    st.header("📈 Model Performance")

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        "Accuracy",
        f"{accuracy:.3f}"
    )

    col2.metric(
        "Precision",
        f"{precision:.3f}"
    )

    col3.metric(
        "Recall",
        f"{recall:.3f}"
    )

    col4.metric(
        "F1 Score",
        f"{f1:.3f}"
    )

    col5.metric(
        "ROC-AUC",
        f"{roc_auc:.3f}"
    )

    st.subheader("Confusion Matrix")

    cm_df = pd.DataFrame(
        cm,
        index=["Actual No Churn", "Actual Churn"],
        columns=["Predicted No Churn", "Predicted Churn"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.subheader("Training Loss")

    loss_df = pd.DataFrame({
        "Iteration": range(
            1,
            len(model.loss_history) + 1
        ),
        "Loss": model.loss_history
    })

    st.line_chart(
        loss_df.set_index("Iteration")
    )


# ============================================================
# PREDICTION
# ============================================================

elif page == "🔮 Prediction":

    st.header("🔮 Customer Churn Prediction")

    st.write(
        """
        Upload a CSV file containing customer information.
        The file should use the same customer attributes as
        the training dataset.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        new_data = pd.read_csv(
            uploaded_file
        )

        st.subheader("Uploaded Data")

        st.dataframe(
            new_data.head(20),
            use_container_width=True
        )

        # Remove target column if present
        prediction_data = new_data.copy()

        if "Churn" in prediction_data.columns:
            prediction_data = prediction_data.drop(
                columns=["Churn"]
            )

        # Convert TotalCharges
        if "TotalCharges" in prediction_data.columns:
            prediction_data["TotalCharges"] = pd.to_numeric(
                prediction_data["TotalCharges"],
                errors="coerce"
            )

        # One-hot encode
        prediction_encoded = pd.get_dummies(
            prediction_data,
            drop_first=True
        )

        # Match training features
        prediction_encoded = prediction_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        prediction_encoded = prediction_encoded.astype(
            float
        )

        # Scale
        prediction_scaled = scaler.transform(
            prediction_encoded
        )

        # Probability
        probabilities = model.predict_proba(
            prediction_scaled
        )

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        # Risk classification
        def assign_risk(probability):

            if probability < 0.30:
                return "Low Risk"

            elif probability <= 0.70:
                return "Medium Risk"

            else:
                return "High Risk"

        results = pd.DataFrame({
            "Churn Probability": probabilities,
            "Prediction": predictions
        })

        results["Prediction"] = results[
            "Prediction"
        ].map({
            0: "No Churn",
            1: "Churn"
        })

        results["Risk Level"] = results[
            "Churn Probability"
        ].apply(
            assign_risk
        )

        results["Churn Probability"] = (
            results["Churn Probability"] * 100
        ).round(2)

        st.subheader("Prediction Results")

        st.dataframe(
            results,
            use_container_width=True
        )

        # Summary
        churn_count = (
            results["Prediction"]
            == "Churn"
        ).sum()

        no_churn_count = (
            results["Prediction"]
            == "No Churn"
        ).sum()

        col1, col2 = st.columns(2)

        col1.metric(
            "Predicted Churn",
            churn_count
        )

        col2.metric(
            "Predicted No Churn",
            no_churn_count
        )

        # Download
        csv = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Predictions",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv"
        )
