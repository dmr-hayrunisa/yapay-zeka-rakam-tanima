# El Yazısı Rakam Tanıma – MLP + 3/5/8 Katlı Çapraz Doğrulama

Yapay Zeka dersi dönem projesi (KMÜ Bilgisayar Mühendisliği, 2026-2027 Güz).

- `YapayZeka_Proje.ipynb` – Jupyter Notebook (çıktılarıyla)
- `YapayZeka_Proje.py` – Spyder sürümü (`# %%` hücreleri)
- `sonuclar/` – grafikler, CSV tablolar, eğitilmiş model

Kurulum: `pip install -r requirements.txt` · Veri seti scikit-learn ile gelir, indirme gerekmez. Tamamı CPU'da ~3–4 dakikada çalışır.

| | 3-fold | 5-fold | 8-fold | Test |
|---|---|---|---|---|
| F1 (macro) | 0,9734 | 0,9812 | 0,9819 | 0,9833 |
