# 🏡 House Price Prediction using Voting Regression

A machine learning project focused on predicting residential property prices in **King County, Washington (Seattle metropolitan area)** using an ensemble learning approach.

The project combines the predictions of three tuned regression algorithms — **Gradient Boosting, XGBoost, and Random Forest** — using a Voting Regressor to improve house-price prediction performance.

The analysis uses **21,613 housing sales records from 2014–2015** and evaluates model performance on previously unseen property sales.

---

## 📊 Model Performance

All models were evaluated on **4,324 unseen house sales**.

### Model Comparison

| Model | R² Score | MAE | RMSE | MAPE |
|---|---:|---:|---:|---:|
| Linear Regression | 0.850 | $82,134 | $144,836 | 15.0% |
| Random Forest (Tuned) | 0.880 | $68,493 | $129,364 | 12.4% |
| XGBoost (Tuned) | 0.903 | $64,981 | $116,232 | 12.1% |
| Gradient Boosting (Tuned) | 0.907 | $63,604 | $114,023 | 11.8% |
| Voting Regressor (Equal Weights) | 0.906 | $63,284 | $114,500 | 11.7% |
| **Voting Regressor (Weighted 5:4:1)** | **0.908** | **$63,131** | **$113,141** | **11.8%** |

### Weighted Voting Configuration

The final ensemble uses the following model weights:

| Base Model | Voting Weight |
|---|---:|
| Gradient Boosting Regressor | 5 |
| XGBoost Regressor | 4 |
| Random Forest Regressor | 1 |

**Weight order:** Gradient Boosting : XGBoost : Random Forest.

The weighted Voting Regressor combines the predictions using:

\[
\hat{y} =
\frac{
5P_{GB}+4P_{XGB}+1P_{RF}
}{10}
\]

Where:

- \(P_{GB}\) = Gradient Boosting prediction
- \(P_{XGB}\) = XGBoost prediction
- \(P_{RF}\) = Random Forest prediction
- \(\hat{y}\) = Final ensemble prediction

The weights allow the stronger boosting models to contribute more heavily to the final prediction.

### Key Findings

- **57%** of predicted prices fall within 10% of the actual sale price.
- **84%** of predictions fall within 20% of the actual sale price.
- The weighted Voting Regressor achieves the highest R² score of **0.908** among the evaluated models.
- The ensemble achieves an MAE of **$63,131** and an RMSE of **$113,141**.
- The improvement from voting is relatively small because Gradient Boosting and XGBoost produce highly correlated errors, with a correlation of **0.97**.
- Random Forest contributes relatively little to the final ensemble. The weight search would eliminate it if permitted, but it is retained to satisfy the project's three-model ensemble design.
- **Known limitation:** Properties priced above $1 million tend to be underestimated by approximately 9%.

---

## 📈 Visualizations

The project includes visualizations to compare individual algorithms, evaluate the final ensemble, and understand the contribution of different features.

### 1. Model Leaderboard

Compares the performance of the seven evaluated algorithms and the selected ensemble models.

![Model Leaderboard](images/model_leaderboard.png)

### 2. Model Evaluation

Visualizes the prediction performance and evaluation results of the regression models.

![Model Evaluation](images/evaluation.png)

### 3. Feature Importance

Highlights the features that contribute to house-price predictions.

![Feature Importance](images/feature_importance.png)

---

## ⚙️ Project Workflow

The project follows a structured machine learning and ensemble modeling pipeline.

### 1. Data Quality Checks

- Examined the dataset for incorrect and inconsistent entries.
- Corrected an invalid 33-bedroom typing error.
- Identified properties appearing multiple times because of resale transactions.
- Prepared the dataset for further analysis and modeling.

### 2. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the relationship between property characteristics and selling prices.

Key areas examined:

- Living area and property size.
- Overall property quality.
- Property view and condition.
- Geographical location.
- Neighbourhood-level price patterns.

### 3. Train-Test Split

- Divided the dataset using an 80:20 ratio.
- Grouped records by house during splitting.
- Ensured that a resold property could not appear in both training and testing datasets.
- Reserved unseen sales for final model evaluation.

### 4. Feature Engineering

Created additional features to improve predictive performance.

The feature engineering process included:

- Property age.
- Renovation-related information.
- Sale-date information.
- Property size relative to neighbouring houses.
- Target encoding of ZIP codes.

### 5. Algorithm Comparison

Seven regression algorithms were compared using cross-validation.

The three strongest candidates were selected for the final ensemble:

1. Gradient Boosting Regressor
2. XGBoost Regressor
3. Random Forest Regressor

Linear Regression was also used as a baseline for performance comparison.

### 6. Hyperparameter Tuning

- Applied randomized search to optimize each of the three selected algorithms.
- Identified improved configurations for Gradient Boosting, XGBoost, and Random Forest.
- Prepared the tuned models for ensemble construction.

### 7. Voting Regressor Construction

Two ensemble configurations were developed and compared.

**A. Equal-Weight Voting**

All three models contribute equally to the final prediction.

\[
\hat{y} = \frac{P_{GB}+P_{XGB}+P_{RF}}{3}
\]

**B. Weighted Voting**

Different weights are assigned to the base models according to their contribution to prediction performance.

The selected configuration uses:

\[
GB:XGB:RF=5:4:1
\]

The weights were selected using out-of-fold training predictions.

### 8. Model Evaluation

The individual models and ensemble configurations were compared using:

- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)
- Prediction error across different property-price ranges

The evaluation also examined the extent to which predictions fell within 10% and 20% of actual selling prices.

### 9. House Price Prediction

Implemented a custom prediction function:

`predict_house_price()`

This function is designed to estimate the selling price of an individual property using its input features.

---

## 🗂️ Project Structure

The repository is organized into the following components:

```text
House-Price-Prediction-using-Voting-Regression/
│
├── data/
│   └── <dataset-file>
│
├── notebooks/
│   └── house_price_voting_regressor.ipynb
│
├── images/
│   ├── model_leaderboard.png
│   ├── evaluation.png
│   └── feature_importance.png
│
├── requirements.txt
│
└── README.md
