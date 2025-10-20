import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
import os

# --- Configuration ---
# Assume we are working with the preprocessed training data
INPUT_CSV = "processed_train.csv"  # Use your preprocessed dataset
TARGET_COL = "implied_volatility"  # Change as needed
TEST_SIZE = 0.3  # 70/30 train-test split

# Create plots directory if it doesn't exist
PLOTS_DIR = "ML Project/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1. Load the preprocessed data.
df = pd.read_csv(INPUT_CSV)
print("Original preprocessed data shape:", df.shape)
print("Columns:", df.columns.tolist())

# Check for NaN values in target variable
nan_count = df[TARGET_COL].isna().sum()
print(f"\nNumber of NaN values in {TARGET_COL}: {nan_count}")
print(f"Percentage of NaN values: {(nan_count/len(df))*100:.2f}%")

# Remove rows with NaN values in target variable
df = df.dropna(subset=[TARGET_COL])
print(f"Shape after removing NaN values from target: {df.shape}")

# 2. Define the feature set and target.
# Include all relevant features including historical volatility and Greeks
num_features = [
    # Basic features
    "option_price_usd", "spot_close", "strike_price", "T", "moneyness", "volume",
    # Historical volatility
    "historical_volatility",
    # Option Greeks
    "delta", "gamma", "theta", "vega"
]

# Check if all required columns exist
missing_cols = [col for col in num_features if col not in df.columns]
if missing_cols:
    print("\nWarning: The following columns are missing from the dataset:")
    print(missing_cols)
    print("\nAvailable columns:", df.columns.tolist())
    raise ValueError("Required columns are missing from the dataset")

# --- Enhanced Feature Engineering ---
print("\nGenerating enhanced features...")

# 1. Price-based features
df['log_moneyness'] = np.log(df['moneyness'])
df['log_strike'] = np.log(df['strike_price'])
df['log_spot'] = np.log(df['spot_close'])
df['price_strike_ratio'] = df['option_price_usd'] / df['strike_price']

# 2. Time decay features
df['sqrt_T'] = np.sqrt(df['T'])
df['log_T'] = np.log(df['T'] + 1e-8)  # Adding small constant to avoid log(0)
df['T_squared'] = df['T'] ** 2

# 3. Volatility features
df['vol_price_ratio'] = df['historical_volatility'] * df['price_strike_ratio']
df['vol_time_ratio'] = df['historical_volatility'] * df['T']

# 4. Greeks interactions
df['delta_gamma'] = df['delta'] * df['gamma']
df['delta_vega'] = df['delta'] * df['vega']
df['gamma_theta'] = df['gamma'] * df['theta']

# 5. Moneyness interactions
df['moneyness_T'] = df['moneyness'] * df['T']
df['moneyness_squared'] = df['moneyness'] ** 2
df['moneyness_vol'] = df['moneyness'] * df['historical_volatility']

# 6. Market dynamics features
df['price_vol_ratio'] = df['option_price_usd'] / (df['historical_volatility'] + 1e-8)
df['normalized_volume'] = np.log1p(df['volume'])  # log1p for volume to handle zeros

# Add new features to the feature list
additional_features = [
    'log_moneyness', 'log_strike', 'log_spot', 'price_strike_ratio',
    'sqrt_T', 'log_T', 'T_squared',
    'vol_price_ratio', 'vol_time_ratio',
    'delta_gamma', 'delta_vega', 'gamma_theta',
    'moneyness_T', 'moneyness_squared', 'moneyness_vol',
    'price_vol_ratio', 'normalized_volume'
]

num_features.extend(additional_features)
print(f"Added {len(additional_features)} new engineered features")

# Separate features (X) and target (y)
X = df[num_features + ["option_type_encoded"]] if "option_type_encoded" in df.columns else df[num_features]
y = df[TARGET_COL]

# Print feature statistics before processing
print("\nFeature Statistics:")
print(df[num_features].describe())

# 3. Split the data chronologically to avoid look-ahead bias.
# Here we use train_test_split with shuffle=False to simulate a time series split.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, shuffle=False)
print("\nTraining set shape:", X_train.shape)
print("Test set shape:", X_test.shape)

# 4. Create a numeric processing pipeline:
#    - First, we generate polynomial features (degree 2) to capture non-linear effects.
#    - Then we scale these features.
numeric_pipeline = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler", StandardScaler())
])

# 5. Build a full preprocessor.
# Here we assume all features in X are numeric. If you had non-numeric features, you could include additional transformers.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, X.columns.tolist())
    ]
)

# 6. Build a full pipeline that:
#    - Applies the preprocessor,
#    - Selects the top k features with SelectKBest (using f_regression),
#    - Fits a simple Linear Regression model.
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_regression, k=15)),  # Increased k to consider more features
    ("model", LinearRegression())
])

# 7. Fit the pipeline on the training data.
pipeline.fit(X_train, y_train)

# 8. Evaluate model performance on the test set.
y_pred = pipeline.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\nModel Performance on Test Set:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)
print("RMSE:", np.sqrt(mse))

# 9. Check which features were selected and their importance
selected_feature_indices = pipeline.named_steps["feature_selection"].get_support(indices=True)
preprocessed_feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
selected_features = [preprocessed_feature_names[i] for i in selected_feature_indices]

# Get feature importance scores
feature_scores = pipeline.named_steps["feature_selection"].scores_
feature_pvalues = pipeline.named_steps["feature_selection"].pvalues_

# Create a DataFrame with feature importance information
feature_importance = pd.DataFrame({
    'Feature': preprocessed_feature_names,
    'Score': feature_scores,
    'P-value': feature_pvalues,
    'Selected': [i in selected_feature_indices for i in range(len(preprocessed_feature_names))]
})

# Sort by score in descending order
feature_importance = feature_importance.sort_values('Score', ascending=False)

print("\nFeature Selection Results:")
print("Top 15 features by importance:")
print(feature_importance.head(15))

# Save feature importance to CSV for further analysis
feature_importance.to_csv("feature_importance.csv", index=False)

def analyze_residuals(y_true, y_pred, X_test, save_dir=PLOTS_DIR):
    """
    Perform comprehensive residual analysis of the model predictions.
    """
    # Convert to numpy arrays to ensure proper indexing
    residuals = np.array(y_true - y_pred)
    
    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Residuals vs Predicted Values
    plt.subplot(2, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residuals vs Predicted Values')
    
    # 2. Residuals Distribution
    plt.subplot(2, 2, 2)
    sns.histplot(residuals, kde=True)
    plt.title('Distribution of Residuals')
    plt.xlabel('Residuals')
    
    # 3. Q-Q Plot
    plt.subplot(2, 2, 3)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title('Q-Q Plot of Residuals')
    
    # 4. Residuals vs Moneyness
    plt.subplot(2, 2, 4)
    plt.scatter(X_test['moneyness'], residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Moneyness')
    plt.ylabel('Residuals')
    plt.title('Residuals vs Moneyness')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'residual_analysis.png'))
    plt.close()
    
    # Calculate residual statistics
    # For large samples, use random subset for Shapiro-Wilk test
    if len(residuals) > 5000:
        sample_size = 5000
        random_indices = np.random.choice(len(residuals), sample_size, replace=False)
        shapiro_residuals = residuals[random_indices]
    else:
        shapiro_residuals = residuals
    
    residual_stats = {
        'Mean Residual': np.mean(residuals),
        'Std Residual': np.std(residuals),
        'Skewness': stats.skew(residuals),
        'Kurtosis': stats.kurtosis(residuals),
        'Shapiro-Wilk p-value': stats.shapiro(shapiro_residuals)[1],
        'Durbin-Watson': durbin_watson(residuals)
    }
    
    return residual_stats

# After model evaluation, add:
print("\nPerforming residual analysis...")
residual_stats = analyze_residuals(y_test, y_pred, X_test)

print("\nResidual Statistics:")
for stat, value in residual_stats.items():
    print(f"{stat}: {value:.4f}")

# Save feature importance and residual statistics
results = {
    'model_metrics': {
        'R2': r2,
        'MSE': mse,
        'RMSE': np.sqrt(mse)
    },
    'residual_stats': residual_stats
}

# Convert to DataFrame and save
pd.DataFrame([results]).to_csv("ML Project/model_evaluation.csv", index=False)
