# Cardiovascular Disease Prediction

**Author:** Shino Shery Oommen  
**University:** Coventry University — MSc Data Science  

---

## About

This project uses machine learning to predict cardiovascular disease from clinical data. Two models were built and compared: **Random Forest** and **XGBoost**.

Both models achieved over 98% accuracy on the test set.

---

## Dataset

Download the dataset here:  
**https://data.mendeley.com/datasets/dzz48mvjht/1**

Save the file as `Cardiovascular_Disease_Dataset.csv` in the same folder as the notebook before running.

---

## How to Run

1. Download the dataset from the link above
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

3. Open the notebook:

```bash
jupyter notebook shinocvd.ipynb
```

---

## Results

| Model | Accuracy | Recall | F1 Score |
|---|---|---|---|
| Random Forest | 98.5% | 99.1% | 0.987 |
| XGBoost | 98.0% | 98.3% | 0.983 |

**Random Forest** performed best overall.

---

## Files

| File | Description |
|---|---|
| `shinocvd.ipynb` | Main analysis notebook |
| `Cardiovascular_Disease_Dataset.csv` | Dataset (download separately) |
