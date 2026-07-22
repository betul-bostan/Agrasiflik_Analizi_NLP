import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, f1_score

# 1. MODELİ VE VERİYİ YÜKLE
try:
    model = joblib.load('model.pkl')
    df = pd.read_csv('responses.csv') # Orijinal veri
except:
    print("Dosyalar bulunamadı.")
    exit()

# Veri Hazırlığı (Hızlıca)
features = ['PC', 'Internet', 'Action', 'War', 'Horror', 'Thriller', 'Mood swings', 'Gender', 'Age']
data = df.copy()
# (Burada veri temizliği yapıldığını varsayıyoruz, basitçe dolduralım)
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = pd.factorize(data[col])[0]
    else:
        data[col] = data[col].fillna(data[col].median())

# Hedef
data['Target'] = data['Getting angry'].apply(lambda x: 1 if x > 3 else 0)
X = data[features]
y = data['Target']

# --- A) K-KAT ÇAPRAZ DOĞRULAMA (K-FOLD) ---
print("\n--- I.1.b K-KAT ÇAPRAZ DOĞRULAMA SONUÇLARI ---")
kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kfold, scoring='accuracy')
print(f"10-Katlı Doğrulama Ortalaması: %{scores.mean()*100:.2f}")

# --- B) TABLO DEĞERLERİ (ÖZGÜLLÜK DAHİL) ---
y_pred = model.predict(X)
cm = confusion_matrix(y, y_pred)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y, y_pred)
recall = recall_score(y, y_pred) # Duyarlılık
specificity = tn / (tn + fp)     # Özgüllük (Bunu elle hesaplıyoruz)
f1 = f1_score(y, y_pred)

print("\n--- I.1.c RAPOR TABLOSU İÇİN DEĞERLER ---")
print(f"Doğruluk (Accuracy)   : {accuracy:.4f}")
print(f"Duyarlılık (Recall)   : {recall:.4f}")
print(f"Özgüllük (Specificity): {specificity:.4f}")
print(f"F1-Skoru              : {f1:.4f}")
print("-" * 30)
