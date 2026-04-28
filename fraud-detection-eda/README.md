![Python](https://img.shields.io/badge/Python-3.9-blue)
![ML](https://img.shields.io/badge/Machine-Learning-green)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

analyse + comparaison + logique métier

📊 Ajoute analyse des données

Dans un notebook :

distribution des classes
histogrammes
corrélations

👉 Mot clé :
EDA (Exploratory Data Analysis)


Missing a fraudulent transaction (false negative) is more costly than flagging a normal one.
---------------------------------------------------------
🚀 Future Improvements
Hyperparameter tuning
Real-time fraud detection EDA API
Dashboard visualization

fraud-detection-eda/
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

✅ The Streamlit app is running successfully for fraud-detection-eda.

Open it in your browser at the URL provided by Streamlit, usually:

http://localhost:8501

-----------------------------------------------------------
## 🚀 Live Demo

Déploiement du projet en ligne : https://frauddetectioneda.streamlit.app