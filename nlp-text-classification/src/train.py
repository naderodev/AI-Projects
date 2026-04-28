import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

from preprocess import clean_text

# load data
df = pd.read_csv("../data/dataset.csv")

# clean
df['text'] = df['text'].apply(clean_text)

X = df['text']
y = df['label']

# vectorization
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model
model = LogisticRegression()
model.fit(X_train, y_train)

# eval
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# save
joblib.dump(model, "../model/model.pkl")
joblib.dump(vectorizer, "../model/vectorizer.pkl")