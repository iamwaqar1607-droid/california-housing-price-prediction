# California Housing Price Prediction

This project was completed as Task 3 of Month 2 of my Machine Learning internship at Arch Technologies. My goal was to build a model that could estimate median house prices in California using information about housing blocks, such as location, rooms, households, population and median income.

I used the California Housing Prices dataset from Kaggle and compared three regression models to see which one performed best.

## Dataset

The dataset (`housing.csv`) contains 20,640 rows and features such as longitude, latitude, housing age, total rooms, total bedrooms, population, households, median income and ocean proximity. The target column is `median_house_value`.

## What I Did

- **Cleaned the data:** Removed duplicate rows, filled missing values in `total_bedrooms` using the median learned from training data, and removed rows where the price was capped at $500,001.
- **Created new features:** Added `rooms_per_household`, `bedrooms_per_room` and `population_per_household`.
- **Converted categorical data:** Converted `ocean_proximity` into numerical indicator columns.
- **Explored the data:** Created charts for the price distribution, feature correlations, prices by location and feature importance.
- **Split the dataset:** Used an 80/20 train-test split (15,740 training rows and 3,935 test rows after cleaning).
- **Selected features:** Used a Random Forest to estimate feature importance and kept features with an importance of at least 0.01.
- **Trained and compared models:** Tested Linear Regression, Random Forest and Gradient Boosting.

## Models Tested

- **Linear Regression:** A baseline model that fits a linear relationship between features and price.
- **Random Forest:** Combines predictions from 100 decision trees.
- **Gradient Boosting:** Builds 200 trees sequentially, with each tree helping correct earlier errors.

## Results

All models were evaluated on the same unseen test set.

| Model | R² | MAE ($) | RMSE ($) |
|---|---:|---:|---:|
| Random Forest | 0.7836 | 30,866 | 46,455 |
| Gradient Boosting | 0.7795 | 32,641 | 46,890 |
| Linear Regression | 0.6164 | 45,154 | 61,847 |

Random Forest performed best in my tests, with an R² of 0.7836 and a mean absolute error (MAE) of about $30,866. This means its predictions were, on average, about $30,866 away from the actual values in the test set. The R² score indicates that the model explains roughly 78% of the variation in the test-set prices.

## Visualizations

The script generates these charts:

- `01_price_distribution.png` — distribution of house prices
- `02_correlation_heatmap.png` — correlations between numerical features
- `03_price_by_location.png` — house prices plotted by geographic location
- `04_feature_importance.png` — feature importance and selected features
- `05_actual_vs_predicted.png` — actual versus predicted prices for the best model

## Tools and Libraries

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## How to Run

1. Clone or download this repository.
2. Place `housing.csv` in the project folder. (The dataset is not included in this repository.)
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the script:

   ```bash
   python housing_price_predictor.py --data housing.csv
   ```

## Files Generated

- `01_price_distribution.png`
- `02_correlation_heatmap.png`
- `03_price_by_location.png`
- `04_feature_importance.png`
- `05_actual_vs_predicted.png`
- `model_comparison.csv`
- `housing_model.pkl`

## What I Learned

This project helped me practise a complete regression workflow, from cleaning and exploring data to creating features, selecting them, training models and comparing results. I also learned how to use regression metrics such as R², MAE and RMSE, and how location and median income can be important signals when predicting house prices.

## Limitations and Possible Improvements

The model is trained on this dataset and should not be treated as a real estate valuation tool. Its predictions are less reliable for some high-priced properties. Possible improvements include tuning the tree-based models with cross-validation, adding more location-related features and testing other regression algorithms.

## Project Structure

```text
california-housing-price-prediction/
├── housing_price_predictor.py
├── requirements.txt
├── model_comparison.csv
├── housing_model.pkl
├── 01_price_distribution.png
├── 02_correlation_heatmap.png
├── 03_price_by_location.png
├── 04_feature_importance.png
├── 05_actual_vs_predicted.png
└── README.md
```

## Acknowledgement

This project was completed as Task 3 of Month 2 of my Machine Learning internship at Arch Technologies.
