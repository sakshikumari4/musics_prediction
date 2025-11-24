# ------------------------------------------------------------
# 1. Imports
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (9, 5)

# ------------------------------------------------------------
# 2. Load data
# ------------------------------------------------------------
spotify_data = pd.read_csv("Spotify_data.csv")

# Drop the useless index column if it exists
spotify_data.drop(columns=[col for col in ["Unnamed: 0", "index"] if col in spotify_data.columns],
                  inplace=True)

print("Shape:", spotify_data.shape)
spotify_data.head()

# ------------------------------------------------------------
# 3. Basic EDA
# ------------------------------------------------------------
# 3-a  Missing values
print("\nMissing values per column:\n", spotify_data.isna().sum())

# 3-b  Quick pairplot for the original 5 features
original_feats = ['Energy', 'Valence', 'Danceability', 'Loudness', 'Acousticness']
sns.pairplot(spotify_data[original_feats + ['Popularity']], diag_kind='kde')
plt.suptitle("Quick pairplot – original 5 features", y=1.02)
plt.show()

# 3-c  Correlation heat-map (numeric only)
numeric_cols = spotify_data.select_dtypes(include=np.number).columns
plt.figure(figsize=(12, 8))
sns.heatmap(spotify_data[numeric_cols].corr(),
            cmap='coolwarm', annot=True, fmt=".2f", linewidths=.5)
plt.title("Correlation matrix – all numeric columns")
plt.show()

# ------------------------------------------------------------
# 4. Extended feature list
#    (add anything you have – Spotify provides >20 audio features)
# ------------------------------------------------------------
extended_features = [
    'Danceability', 'Energy', 'Key', 'Loudness', 'Mode', 'Speechiness',
    'Acousticness', 'Instrumentalness', 'Liveness', 'Valence', 'Tempo',
    'Duration_ms', 'Time_signature'
]

# Keep only columns that actually exist in the file
extended_features = [f for f in extended_features if f in spotify_data.columns]

X = spotify_data[extended_features]
y = spotify_data['Popularity']

# ------------------------------------------------------------
# 5. Train / Validation / Test split
#    (80 % train, 10 % validation during CV, 10 % final test)
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# ------------------------------------------------------------
# 6. Scaling
# ------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ------------------------------------------------------------
# 7. Hyper-parameter tuning (Random Forest)
# ------------------------------------------------------------
param_grid = {
    'n_estimators': [200, 400, 600],
    'max_features': ['sqrt', 'log2', 0.3],
    'max_depth': [None, 10, 20, 40],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid = GridSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train_scaled, y_train)

print("Best RF params:", grid.best_params_)
print("Best CV RMSE :", -grid.best_score_)

best_model = grid.best_estimator_

# ------------------------------------------------------------
# 8. Final evaluation on the untouched test set
# ------------------------------------------------------------
y_pred = best_model.predict(X_test_scaled)

rmse = mean_squared_error(y_test, y_pred, squared=False)
r2   = r2_score(y_test, y_pred)

print(f"Test RMSE : {rmse:.3f}")
print(f"Test R²   : {r2:.3f}")

# ------------------------------------------------------------
# 9. Diagnostics
# ------------------------------------------------------------
# 9-a  Actual vs Predicted scatter
plt.figure(figsize=(7, 7))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual popularity")
plt.ylabel("Predicted popularity")
plt.title(f"Random Forest – actual vs predicted (RMSE={rmse:.2f})")
plt.show()

# 9-b  Feature importance
importances = pd.Series(best_model.feature_importances_,
                        index=extended_features).sort_values(ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values, y=importances.index, palette='viridis')
plt.title("Feature importance – Random Forest")
plt.xlabel("Mean decrease in impurity")
plt.show()