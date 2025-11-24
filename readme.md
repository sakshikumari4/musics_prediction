Here is a **short and simple README.md** for your GitHub repo:

---

# 🎵 Spotify Popularity Prediction

This project predicts a song’s **popularity score** using Spotify audio features with a **Random Forest Regressor**.

## 📌 Features Used

* Danceability
* Energy
* Loudness
* Speechiness
* Acousticness
* Instrumentalness
* Liveness
* Valence
* Tempo
* Duration_ms
* Time_signature
* Key, Mode

## 📊 What the Project Does

* Loads and cleans Spotify data
* Exploratory Data Analysis (pairplot + correlation heatmap)
* Splits into train/test
* Scales features
* Tunes Random Forest using GridSearchCV
* Evaluates model using RMSE & R²
* Shows actual vs predicted plot
* Shows feature importance

## 🧠 Model Performance

Example (your results may vary):

```
Test RMSE : ~6
Test R²   : ~0.75–0.80
```

## 🚀 How to Run

```bash
pip install -r requirements.txt
python your_script_name.py
```

Or install manually:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## 📂 Files

* `Spotify_data.csv` – dataset
* `main.py` / `.ipynb` – model code
* Plots are shown during execution

## ⭐ Notes

* Random Forest works well on Spotify audio features
* Energy, Danceability, Loudness, and Valence are usually most important

---

If you want an even **shorter** version or want help creating `requirements.txt`, tell me!



## Images

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/e0e83103-d2c3-4fa1-b7a1-21bf45f57c0c" />
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/81b1e7d0-3700-48ed-8260-bdd04f3bf950" />
