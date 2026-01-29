import streamlit as st
import pandas as pd
import joblib

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="Agresiflik Analizi (Final)", 
    page_icon="🧠", 
    layout="centered"
)

# --- MODELİ TAZE YÜKLE (ÖNBELLEKSİZ) ---
# Cache kullanmıyoruz ki yeni model.pkl dosyasını anında görsün.
def get_model():
    try:
        model = joblib.load('model.pkl')
        return model
    except:
        return None

model = get_model()

# --- BAŞLIK VE TASARIM ---
st.title("🧠 Çocuklarda Şiddet ve Agresiflik Analizi")
st.markdown("""
Bu sistem, çocuğun **medya tüketimi (oyun, film)** ve **psikolojik göstergelerini** analiz ederek 
agresiflik riskini hesaplar.
""")
st.info("ℹ️ Not: Değerlendirme 1 (En Düşük) ile 5 (En Yüksek) arasındadır.")
st.markdown("---")

# --- GİRİŞ FORMU ---
if model is None:
    st.error("❌ HATA: 'model.pkl' dosyası bulunamadı! Lütfen önce eğitim kodunu çalıştırın.")
else:
    with st.form("analiz_formu"):
        st.subheader("1. Dijital Ayak İzi ve Şiddet İçeriği")
        
        col1, col2 = st.columns(2)
        with col1:
            pc = st.slider("💻 Bilgisayar/Oyun Süresi", 1, 5, 1)
            war = st.slider("⚔️ Savaş Filmleri", 1, 5, 1)
            action = st.slider("💥 Aksiyon İçerikleri", 1, 5, 1)
        with col2:
            internet = st.slider("🌐 Genel İnternet Kullanımı", 1, 5, 1)
            horror = st.slider("🩸 Korku/Kan İçeriği", 1, 5, 1)
            thriller = st.slider("😱 Gerilim Dozu", 1, 5, 1)

        st.markdown("---")
        st.subheader("2. Psikolojik ve Kişisel Durum")
        
        col3, col4 = st.columns(2)
        with col3:
            # JOKER ÖZELLİK
            mood = st.select_slider(
                "⚡ Ani Ruh Hali Değişimleri (Mood Swings)", 
                options=[1, 2, 3, 4, 5], 
                value=1,
                help="Çocuğun duygudurumu gün içinde aniden değişiyor mu?"
            )
        with col4:
            age = st.number_input("Yaş", 12, 30, 20)
            gender_input = st.radio("Cinsiyet", ["Erkek", "Kadın"], horizontal=True)

        # ANALİZ BUTONU
        submit = st.form_submit_button("🚀 RİSK ANALİZİNİ BAŞLAT", type="primary")

    # --- SONUÇ EKRANI ---
    if submit:
        # 1. Veriyi Hazırla (Eğitim sırasıyla BİREBİR aynı olmalı)
        gender_val = 1 if gender_input == "Erkek" else 0
        
        # Bu sıralama fix_logic.py ile aynıdır
        input_data = pd.DataFrame({
            'PC': [pc],
            'Internet': [internet],
            'Action': [action],
            'War': [war],
            'Horror': [horror],
            'Thriller': [thriller],
            'Mood swings': [mood],
            'Gender': [gender_val],
            'Age': [age]
        })

        # 2. Tahmin Yap
        # Olasılıkları alalım (0: Sakin, 1: Agresif)
        proba = model.predict_proba(input_data)[0]
        agresiflik_riski = proba[1] 

        st.markdown("---")
        st.subheader("📊 Analiz Raporu")

        # 3. Görselleştirme
        if agresiflik_riski < 0.20:
            st.success(f"✅ ÇOK DÜŞÜK RİSK (GÜVENLİ): %{agresiflik_riski*100:.1f}")
            st.write("Çocuğun profili **sakin** görünüyor. Endişelenecek bir durum yok.")
            st.progress(int(agresiflik_riski*100))
            st.balloons()
            
        elif agresiflik_riski < 0.50:
            st.info(f"⚠️ DÜŞÜK-ORTA RİSK: %{agresiflik_riski*100:.1f}")
            st.write("Bazı risk faktörleri var ancak kritik seviyede değil.")
            st.progress(int(agresiflik_riski*100))
            
        elif agresiflik_riski < 0.80:
            st.warning(f"🚫 YÜKSEK RİSK: %{agresiflik_riski*100:.1f}")
            st.write("Dikkat! Şiddet içerikli medya tüketimi ve ruh hali değişimleri agresifliği tetikliyor.")
            st.progress(int(agresiflik_riski*100))
            
        else:
            st.error(f"🚨 KRİTİK SEVİYE: %{agresiflik_riski*100:.1f}")
            st.write("Model, **çok yüksek agresiflik eğilimi** tespit etti. Uzman desteği önerilir.")
            st.progress(int(agresiflik_riski*100))
            
        # Debug (Kontrol amaçlı küçük yazı)
        with st.expander("Modelin Gördüğü Veriler"):
            st.dataframe(input_data)