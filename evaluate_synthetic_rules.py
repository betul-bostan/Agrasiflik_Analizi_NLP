import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. MODELİ YÜKLE
try:
    model = joblib.load('model.pkl')
    print("✅ Model başarıyla yüklendi.")
except:
    print("❌ HATA: Model dosyası bulunamadı.")
    exit()

# 2. TEST İÇİN 1000 TANE RASTGELE ÖĞRENCİ YARAT
print("🧪 1000 Adet Test Verisi Üretiliyor...")
features = ['PC', 'Internet', 'Action', 'War', 'Horror', 'Thriller', 'Mood swings', 'Gender', 'Age']

# 1-5 arası rastgele puanlar
X_test = pd.DataFrame(np.random.randint(1, 6, size=(1000, 7)), 
                      columns=['PC', 'Internet', 'Action', 'War', 'Horror', 'Thriller', 'Mood swings'])
X_test['Gender'] = np.random.randint(0, 2, size=1000)
X_test['Age'] = np.random.randint(12, 30, size=1000)

# 3. GERÇEK CEVAPLARI BELİRLE (Bizim Kurala Göre)
# Kuralımız neydi? (PC + War + Horror + Action + 1.5*Mood) > 18 ise Agresif(1)
def gercek_kural(row):
    puan = row['PC'] + row['War'] + row['Horror'] + row['Action'] + (row['Mood swings'] * 1.5)
    return 1 if puan > 18 else 0

y_true = X_test.apply(gercek_kural, axis=1)

# 4. MODEL TAHMİN ETSİN
print("🧠 Model Tahmin Yapıyor...")
y_pred = model.predict(X_test)

# 5. SONUÇLARI HESAPLA
basari = accuracy_score(y_true, y_pred)
print(f"\n🏆 MODEL BAŞARI ORANI (ACCURACY): %{basari*100:.2f}")

print("\n--- DETAYLI SINIFLANDIRMA RAPORU ---")
print(classification_report(y_true, y_pred, target_names=['Sakin (0)', 'Agresif (1)']))

# 6. KARIŞIKLIK MATRİSİ ÇİZ (Görsel)
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Tahmin: Sakin', 'Tahmin: Agresif'], yticklabels=['Gerçek: Sakin', 'Gerçek: Agresif'])
plt.title('Model Performansı (Confusion Matrix)')
plt.ylabel('Gerçek Durum')
plt.xlabel('Modelin Tahmini')
plt.show()
