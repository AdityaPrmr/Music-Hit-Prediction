# Music Genre Classification Project

This repository contains a machine learning pipeline for **music genre classification** across different decades.  
The workflow includes **Exploratory Data Analysis (EDA)**, **data preprocessing**, and **model training & evaluation**.

---

## 📂 Project Structure

- `EDA.ipynb` → Exploratory Data Analysis notebook  
  - Combined 6 datasets of music (1960s–2010s)  
  - Created a timeline feature to represent decades  
  - One-Hot Encoded categorical variables  
  - Dropped unused columns  
  - Checked data types, null values, and target distribution  
  - Conducted correlation analysis  
  - Detected outliers for data cleaning  

- `Model_training.ipynb` → Model Training notebook  
  - Loaded cleaned dataset (`cleaned_EDA_FE_music_data.csv`)  
  - Split into features (X) and target (y)  
  - Scaled features using **RobustScaler**  
  - Trained classification models  
  - Evaluated models using **accuracy, classification report, confusion matrix**  
  - Used **RandomizedSearchCV** for hyperparameter tuning  
  - Saved final model(s) using **joblib**  

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Install Dependencies
Make sure you have Python 3.8+ installed. Install required packages:
```bash
pip install -r requirements.txt
```

### 3. Run the Notebooks
Launch Jupyter Notebook or JupyterLab to explore the workflow:
```bash
jupyter notebook
```
or
```bash
jupyter lab
```

---

## 📊 Workflow Summary

1. **Data Preparation & EDA**
   - Collected datasets from multiple decades  
   - Engineered features (timeline, one-hot encoding)  
   - Cleaned data and analyzed correlations & distributions  

2. **Model Training & Evaluation**
   - Feature scaling with **RobustScaler**  
   - Multiple ML models trained (classification task)  
   - Hyperparameter optimization with **RandomizedSearchCV**  
   - Performance measured with **classification metrics**  
   - Best-performing model saved for reuse  

---

## 🛠 Requirements

Add your dependencies in `requirements.txt`.  
Common libraries include:
- pandas  
- numpy  
- matplotlib  
- seaborn  
- scikit-learn  
- joblib  
- jupyter  

Install them via:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.  
Feel free to fork the repo and submit a pull request.

---
