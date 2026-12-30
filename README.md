# House Price Prediction using Voting Regression

Estimating house prices in King County, Washington (Seattle area) by combining the three best of seven algorithms in a Voting Regressor, using 21,613 sales from 2014–2015.

## Results (4,324 unseen sales)

| Model | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Linear regression | 0.850 | $82,134 | $144,836 | 15.0% |
| Random Forest (tuned) | 0.880 | $68,493 | $129,364 | 12.4% |
| XGBoost (tuned) | 0.903 | $64,981 | $116,232 | 12.1% |
| Gradient Boosting (tuned) | 0.907 | $63,604 | $114,023 | 11.8% |
| Voting, equal weights | 0.906 | $63,284 | $114,500 | 11.7% |
| **Voting, weighted 5 : 4 : 1** | **0.908** | **$63,131** | **$113,141** | **11.8%** |

Weights are in the order Gradient Boosting : XGBoost : Random Forest.

- **57%** of estimates are within 10% of the sale price, and **84%** are within 20%
- **The gain from voting is small**, because the two boosting models make nearly the same errors (correlation 0.97)
- **Random Forest contributes little.** The weight search would drop it if allowed; it is kept because the project calls for three models
- **Known weakness:** homes above $1 million are underestimated by about 9%

![Model leaderboard](images/model_leaderboard.png)
![Evaluation](images/evaluation.png)
![Feature importance](images/feature_importance.png)

## Workflow

1. **Quality checks** – a 33-bedroom typing error fixed, resold homes identified
2. **EDA** – price against size, quality, view, location and neighbourhood
3. **Train/test split** – 80/20, grouped by house so a resold home is never on both sides
4. **Feature engineering** – age, renovation, sale date, size relative to neighbours, target-encoded zip code
5. **Training** – seven algorithms compared with cross-validation, top three selected
6. **Tuning** – randomised search for each of the three
7. **Voting** – equal weights against weights chosen on out-of-fold training predictions
8. **Evaluation** – R², MAE, RMSE, MAPE and error by price band
9. **Inference** – `predict_house_price()` for a single home

## Run it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/house_price_voting_regressor.ipynb
```

**Tech stack:** Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, XGBoost
