import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')

stop_words = set(stopwords.words('indonesian'))

#LOADDATASET
from google.colab import files
uploaded = files.upload()
data = pd.read_csv(next(iter(uploaded)))

print("Jumlah data:", len(data))
print("\nCek missing value:")
print(data.isnull().sum())

#ambil kolom penting dan hapus missing value
data = data[['narasi', 'label']].dropna()

print("\nDistribusi label:")
print(data['label'].value_counts())

print("\nDistribusi label (persentase):")
print(data['label'].value_counts(normalize=True) * 100)

#PREPROCESSINGTEKS
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)      #hapusURL
    text = re.sub(r'\d+', '', text)          #hapusangka
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )                                        #hapustandabaca
    text = ' '.join(
        word for word in text.split()
        if word not in stop_words
    )                                        #hapusstopwords
    return text

data['clean_text'] = data['narasi'].apply(clean_text)

#SPLITDATA
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']   #menjagaproporsilabel
)

#PIPELINEMODEL
model = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1,2)
    )),
    ('nb', MultinomialNB())
])

#TRAINING
model.fit(X_train, y_train)

#EVALUASI
y_pred = model.predict(X_test)

print("\n HASIL EVALUASI MODEL")
print("Akurasi:", accuracy_score(y_test, y_pred))
print("\n Laporan Klasifikasi:")
print(classification_report(y_test, y_pred))

#CONFUSIONMATRIX
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix - Naive Bayes')
plt.show()

# CONTOH PREDIKSI TEKS BARU
contoh_teks = [
    "Vaksin menyebabkan manusia jadi magnet",
    "Pemerintah menyalurkan bantuan untuk warga terdampak"
]

prediksi = model.predict(contoh_teks)

print("\n CONTOH PREDIKSI")
for teks, hasil in zip(contoh_teks, prediksi):
    print(f"Teks: {teks}")
    print(f"Prediksi Label: {hasil}")
    print("-" * 40)
