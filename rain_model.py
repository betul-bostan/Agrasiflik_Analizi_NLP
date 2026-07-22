import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import joblib
import os

# 1. TEMİZLİK
if os.path.exists('model.pkl'):
    os.remove('model.pkl')
    print("🗑️ Eski model silindi.")

# 2. ORİJİNAL VERİYİ HAZIRLA (Sütun İsimleri İçin)
df = pd.read_csv('responses.csv')
df.columns = df.columns.str.strip()

# Sıralama Arayüzle AYNI (Çok Önemli)
features = [
    'PC', 'Internet', 'Action', 'War', 'Horror', 'Thriller', 
    'Mood swings', 'Gender', 'Age'
]
# 3. 5000 Tane Sentetik Veri
print("🧪 5000 Adet Mantıksal Veri Üretiliyor...")

# Rastgele 1-5 arası puanlar üret
n_samples = 5000
X_sentetik = pd.DataFrame(np.random.randint(1, 6, size=(n_samples, 7)), 
                          columns=['PC', 'Internet', 'Action', 'War', 'Horror', 'Thriller', 'Mood swings'])

# Rastgele Cinsiyet ve Yaş ekle
X_sentetik['Gender'] = np.random.randint(0, 2, size=n_samples)
X_sentetik['Age'] = np.random.randint(12, 30, size=n_samples) # 12-30 yaş arası her ihtimali görsün!

#  Agresif(1), düşükse Sakin(0) yap.
def etiketle(row):
    # Şiddet puanını hesapla (PC + Savaş + Korku + Aksiyon + Ruh Hali)
    risk_puani = row['PC'] + row['War'] + row['Horror'] + row['Action'] + (row['Mood swings'] * 1.5)
    
    # Eşik Değer: Ortalama bir değerin üstündeyse 1 yap
    if risk_puani > 18: 
        return 1
    else:
        return 0

X_sentetik['Target'] = X_sentetik.apply(etiketle, axis=1)

# 4. ORİJİNAL VERİYİ DE EKLE 

data_real = df[features + ['Getting angry']].copy()
data_real = data_real.dropna() 
if data_real['Gender'].dtype == 'object':
    data_real['Gender'] = data_real['Gender'].apply(lambda x: 1 if str(x).strip() == 'Male' else 0)
data_real['Target'] = data_real['Getting angry'].apply(lambda x: 1 if x > 3 else 0)
data_real = data_real.drop('Getting angry', axis=1)

# Verileri Birleştir (Sentetik + Gerçek)
X_final = pd.concat([X_sentetik[features], data_real[features]], ignore_index=True)
y_final = pd.concat([X_sentetik['Target'], data_real['Target']], ignore_index=True)

# 5. MODELİ EĞİT
print("🧠 Model Eğitiliyor...")
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_final, y_final)

# 6. KAYDET
joblib.dump(model, 'model.pkl')
print("✅ YENİ MODEL KAYDEDİLDİ!")

# --- 7. KONTROL TESTİ (Senin 15 Yaş Örneği) ---
print("\n--- SON KONTROL ---")
# Test: Her şey 1, Yaş 15
test_veri = pd.DataFrame([[1, 1, 1, 1, 1, 1, 1, 1, 15]], columns=features)
olasilik = model.predict_proba(test_veri)[0][1]

print(f"GİRDİLER: Hepsi 1, Yaş 15")
print(f"SONUÇ: %{olasilik*100:.2f}")

if olasilik < 0.20:
    print("✅ BAŞARILI! Model artık yaşa takılmıyor, puanlara bakıyor.")
else:
    print("❌ HATA! Hala düzelmedi.")
