
![Python](https://img.shields.io/badge/Python-3.9-blue)
![ML](https://img.shields.io/badge/Machine-Learning-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

💰 Fraud Detection System
📌 Overview

This project detects fraudulent financial transactions using machine learning on highly imbalanced data.
---------------------------------------------------------
⚠️ Problem

Fraud datasets are extremely imbalanced, making standard accuracy unreliable.
---------------------------------------------------------
⚙️ Approach
Data preprocessing
Handling class imbalance using SMOTE
Training multiple models:
Logistic Regression
Random Forest
XGBoost
---------------------------------------------------------
📊 Evaluation Metrics
Precision
Recall
F1-score
ROC-AUC
---------------------------------------------------------
📈 Results

XGBoost achieved the best performance in terms of ROC-AUC and recall.
---------------------------------------------------------
🧠 Key Insight

Detecting fraud requires prioritizing recall to minimize false negatives.
---------------------------------------------------------
🚀 Future Improvements
Hyperparameter tuning
Real-time fraud detection API
Dashboard visualization

fraud-detection/
 ├── data/
 ├── src/
 │    ├── train.py
 │    ├── preprocess.py
 ├── notebooks/
 ├── model/
 ├── app.py
 ├── README.md
 └── requirements.txt

---------------------------------------------------------

Comment RUN le projet
📦 Installer dépendances
pip install pandas scikit-learn xgboost imbalanced-learn streamlit

▶️ Lancer training
cd src
python train.py

🚀 Lancer dashboard
streamlit run app.py

-----------------------------------------------------------

✅ The Streamlit app is running successfully for fraud-detection.

Open it in your browser at the URL provided by Streamlit, usually:

http://localhost:8501

-----------------------------------------------------------
## 🚀 Live Demo

Déploiement du projet en ligne : https://frauddetection.streamlit.app