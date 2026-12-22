# -*- coding: utf-8 -*-
"""
El Yazısı Rakam Tanıma - MLP + 3/5/8 Katlı Çapraz Doğrulama
Spyder: hücreleri Ctrl+Enter ile tek tek, F5 ile tamamını çalıştırın.
Gerekli: numpy pandas matplotlib seaborn scikit-learn joblib
"""

# %% El Yazısı Rakam Tanıma için Yapay Sinir Ağı Modelinin Çapraz Doğrulama ile Eğitilmesi ve Değerlendirilmesi
# **Ders:** Yapay Zeka — Karamanoğlu Mehmetbey Üniversitesi, Bilgisayar Mühendisliği
# Bu not defterinde:
# 1. sklearn *digits* veri seti (8×8 gri seviye el yazısı rakam görüntüleri, 10 sınıf) ile çok katmanlı algılayıcı (MLP) modeli eğitilir.
# 2. Model **3, 5 ve 8 katlı (k-fold) çapraz doğrulama** ile değerlendirilir; Accuracy, Precision, Recall ve **F1** skorları karşılaştırılır.
# 3. Her fold için **eğitim eğrileri** (epoch'a göre kayıp ve doğruluk) çizilir.
# 4. **Öğrenme eğrisi** (eğitim verisi miktarına göre başarı) çizilir.
# 5. **Underfitting** ve **overfitting** durumları bilinçli olarak oluşturulup uygun model ile karşılaştırılır.
# 6. Son model hiç görülmemiş test verisinde değerlendirilir ve klasik makine öğrenmesi modelleriyle kıyaslanır.
# Kod Google Colab'da ek kurulum gerektirmeden çalışır (`Runtime > Run all`).

# %%
import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import load_digits
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     learning_curve, cross_validate)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, log_loss, confusion_matrix,
                             classification_report)
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 42
np.random.seed(SEED)
OUT = "sonuclar"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 10})

# %% 1. Veri setinin yüklenmesi ve incelenmesi

# %%
digits = load_digits()
X, y = digits.data, digits.target
print("Örnek sayısı:", X.shape[0], "| Öznitelik sayısı:", X.shape[1], "| Sınıf sayısı:", len(np.unique(y)))
print("Piksel değer aralığı:", X.min(), "-", X.max())

fig, axes = plt.subplots(2, 10, figsize=(12, 2.8))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(digits.images[i], cmap="gray_r")
    ax.set_title(f"Etiket: {y[i]}", fontsize=8); ax.axis("off")
plt.suptitle("Veri setinden örnek görüntüler (8×8 piksel)")
plt.tight_layout(); plt.savefig(f"{OUT}/01_ornek_goruntuler.png"); plt.show()

counts = pd.Series(y).value_counts().sort_index()
plt.figure(figsize=(6, 3))
plt.bar(counts.index, counts.values, color="#4C72B0")
plt.xticks(range(10)); plt.xlabel("Sınıf (rakam)"); plt.ylabel("Örnek sayısı")
plt.title("Sınıf dağılımı"); plt.tight_layout()
plt.savefig(f"{OUT}/02_sinif_dagilimi.png"); plt.show()
print(counts.to_dict())

# %% 2. Eğitim / test ayrımı
# Verinin %20'si **hiç dokunulmadan** son test için ayrılır (stratified). Çapraz doğrulama yalnızca kalan %80 üzerinde yapılır.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
print("Eğitim:", X_train.shape, "| Test:", X_test.shape)

# %% 3. Model ve epoch bazlı eğitim fonksiyonu
# Model: **MLP (64 nöronlu tek gizli katman, ReLU, Adam, L2 düzenlileştirme α=0.01)**.
# `partial_fit` ile her epoch ayrı yürütülür; böylece her epoch sonunda eğitim ve doğrulama kaybı/doğruluğu kaydedilip **eğitim eğrisi** çizilebilir.
# Standartlaştırma (StandardScaler) veri sızıntısını önlemek için **yalnızca o fold'un eğitim kısmına** fit edilir.

# %%
CLASSES = np.arange(10)
CONFIGS = {
    "Uygun model":    dict(hidden_layer_sizes=(64,),       alpha=1e-2),
    "Underfit model": dict(hidden_layer_sizes=(2,),        alpha=1e-4),
    "Overfit model":  dict(hidden_layer_sizes=(512, 512),  alpha=0.0),
}

def make_mlp(cfg, seed=SEED, **extra):
    return MLPClassifier(solver="adam", learning_rate_init=1e-3, batch_size=32,
                         random_state=seed, **cfg, **extra)

def train_with_history(Xa, ya, Xv, yv, cfg, epochs=60, seed=SEED):
    scaler = StandardScaler().fit(Xa)
    Xa_s, Xv_s = scaler.transform(Xa), scaler.transform(Xv)
    model = make_mlp(cfg, seed)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    for _ in range(epochs):
        model.partial_fit(Xa_s, ya, classes=CLASSES)
        hist["train_loss"].append(log_loss(ya, model.predict_proba(Xa_s), labels=CLASSES))
        hist["val_loss"].append(log_loss(yv, model.predict_proba(Xv_s), labels=CLASSES))
        hist["train_acc"].append(model.score(Xa_s, ya))
        hist["val_acc"].append(model.score(Xv_s, yv))
    return model, scaler, {k: np.array(v) for k, v in hist.items()}

def metrics(y_true, y_pred):
    return {"Accuracy":  accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="macro"),
            "Recall":    recall_score(y_true, y_pred, average="macro"),
            "F1":        f1_score(y_true, y_pred, average="macro")}

# %% 4. 3, 5 ve 8 katlı çapraz doğrulama
# Her k değeri için `StratifiedKFold` kullanılır (her fold'da sınıf oranları korunur). Her fold'da model sıfırdan eğitilir ve doğrulama kısmında metrikler hesaplanır.

# %%
K_VALUES = [3, 5, 8]
EPOCHS = 60
rows, histories = [], {}
for k in K_VALUES:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    histories[k] = []
    t0 = time.time()
    for fold, (tr, va) in enumerate(skf.split(X_train, y_train), 1):
        model, scaler, hist = train_with_history(X_train[tr], y_train[tr],
                                                 X_train[va], y_train[va],
                                                 CONFIGS["Uygun model"], EPOCHS)
        y_pred = model.predict(scaler.transform(X_train[va]))
        m = metrics(y_train[va], y_pred)
        rows.append({"k": k, "Fold": fold, "Eğitim örn.": len(tr), "Doğrulama örn.": len(va),
                     "Eğitim acc": hist["train_acc"][-1], **m})
        histories[k].append(hist)
    print(f"k={k}: {k} fold tamamlandı ({time.time()-t0:.1f} sn)")

fold_df = pd.DataFrame(rows)
fold_df.to_csv(f"{OUT}/fold_sonuclari.csv", index=False)
print(fold_df.round(4).to_string())

# %%
summary = fold_df.groupby("k")[["Accuracy", "Precision", "Recall", "F1"]].agg(["mean", "std"])
pretty = pd.DataFrame({m: [f"{summary.loc[k,(m,'mean')]:.4f} ± {summary.loc[k,(m,'std')]:.4f}" for k in K_VALUES]
                       for m in ["Accuracy", "Precision", "Recall", "F1"]}, index=[f"{k}-fold" for k in K_VALUES])
pretty.to_csv(f"{OUT}/kfold_ozet.csv")
print(pretty.to_string())

# %%
metric_names = ["Accuracy", "Precision", "Recall", "F1"]
colors = {3: "#4C72B0", 5: "#DD8452", 8: "#55A868"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
w = 0.25
for i, k in enumerate(K_VALUES):
    means = [summary.loc[k, (m, "mean")] for m in metric_names]
    stds  = [summary.loc[k, (m, "std")]  for m in metric_names]
    axes[0].bar(np.arange(4) + (i-1)*w, means, w, yerr=stds, capsize=3,
                label=f"{k}-fold", color=colors[k])
axes[0].set_xticks(range(4)); axes[0].set_xticklabels(metric_names)
lo = fold_df[metric_names].values.min()
axes[0].set_ylim(max(0, lo - 0.03), 1.0); axes[0].set_ylabel("Skor (ortalama ± std)")
axes[0].set_title("k değerine göre metrik karşılaştırması"); axes[0].legend()

sns.boxplot(data=fold_df, x="k", y="F1", ax=axes[1], palette=[colors[k] for k in K_VALUES], hue="k", legend=False)
sns.stripplot(data=fold_df, x="k", y="F1", ax=axes[1], color="black", size=5)
axes[1].set_xticks(range(3)); axes[1].set_xticklabels([f"{k}-fold" for k in K_VALUES]); axes[1].set_xlabel("")
axes[1].set_title("Fold bazında F1 skorlarının dağılımı")
plt.tight_layout(); plt.savefig(f"{OUT}/03_kfold_karsilastirma.png"); plt.show()

# %% 5. Eğitim eğrileri (epoch'a göre)
# Her k değeri için tüm fold'ların eğitim/doğrulama kayıp ve doğruluk eğrilerinin **ortalaması** (çizgi) ve **standart sapması** (gölge) gösterilir.

# %%
fig, axes = plt.subplots(len(K_VALUES), 2, figsize=(12, 3.4*len(K_VALUES)))
ep = np.arange(1, EPOCHS+1)
for r, k in enumerate(K_VALUES):
    for c, (key, title) in enumerate([("loss", "Kayıp (log-loss)"), ("acc", "Doğruluk")]):
        ax = axes[r, c]
        for split, col, lab in [("train", "#4C72B0", "Eğitim"), ("val", "#C44E52", "Doğrulama")]:
            arr = np.stack([h[f"{split}_{key}"] for h in histories[k]])
            mu, sd = arr.mean(0), arr.std(0)
            ax.plot(ep, mu, color=col, label=lab); ax.fill_between(ep, mu-sd, mu+sd, color=col, alpha=0.2)
        ax.set_title(f"{k}-fold — {title}"); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend()
        if key == "acc": ax.set_ylim(0.8, 1.005)
plt.tight_layout(); plt.savefig(f"{OUT}/04_egitim_egrileri.png"); plt.show()

for k in K_VALUES:
    vl = np.stack([h["val_loss"] for h in histories[k]]).mean(0)
    print(f"k={k}: son epoch eğitim kaybı={np.mean([h['train_loss'][-1] for h in histories[k]]):.4f}, "
          f"doğrulama kaybı={vl[-1]:.4f}, en düşük doğrulama kaybı epoch {vl.argmin()+1}'de")

# %% 6. Öğrenme eğrisi (eğitim verisi miktarına göre)
# Eğitim verisinin %10'undan %100'üne kadar farklı oranlarla model eğitilir; eğitim ve doğrulama F1 skorları 3-fold ve 5-fold çapraz doğrulama ile hesaplanır.

# %%
def lc(cfg, k):
    pipe = make_pipeline(StandardScaler(), make_mlp(cfg, max_iter=300))
    sizes, tr, va = learning_curve(pipe, X_train, y_train,
                                   cv=StratifiedKFold(k, shuffle=True, random_state=SEED),
                                   train_sizes=np.linspace(0.1, 1.0, 8), scoring="f1_macro",
                                   n_jobs=-1, shuffle=True, random_state=SEED)
    return sizes, tr, va

lc_results = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, k in zip(axes, [3, 5]):
    sizes, tr, va = lc(CONFIGS["Uygun model"], k)
    lc_results[k] = (sizes, tr, va)
    for arr, col, lab in [(tr, "#4C72B0", "Eğitim F1"), (va, "#C44E52", "Doğrulama F1")]:
        ax.plot(sizes, arr.mean(1), "o-", color=col, label=lab)
        ax.fill_between(sizes, arr.mean(1)-arr.std(1), arr.mean(1)+arr.std(1), color=col, alpha=0.2)
    ax.set_title(f"Öğrenme eğrisi — {k}-fold"); ax.set_xlabel("Eğitim örneği sayısı")
    ax.set_ylabel("F1 (macro)"); ax.set_ylim(0.6, 1.01); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/05_ogrenme_egrisi.png"); plt.show()
for k,(s,tr,va) in lc_results.items():
    print(f"{k}-fold: {s[0]} örnekle doğrulama F1={va.mean(1)[0]:.4f}  ->  {s[-1]} örnekle {va.mean(1)[-1]:.4f}")

# %% 7. Underfitting ve overfitting analizi
# - **Underfit model:** Gizli katmanda yalnızca 2 nöron → modelin kapasitesi veriyi öğrenmeye yetmez; hem eğitim hem doğrulama başarısı düşüktür.
# - **Overfit model:** 2 gizli katman × 512 nöron (~300 bin parametre), düzenlileştirme yok, ve yalnızca az sayıda (eğitim verisinin %15'i) örnekle uzun süre eğitim → model eğitim verisini ezberler; eğitim kaybı sıfıra yaklaşırken doğrulama kaybı bir noktadan sonra **yükselir**.
# - **Uygun model:** 64 nöron + L2 düzenlileştirme.
# Karşılaştırma aynı 5-fold bölmeleri üzerinde yapılır.

# %%
EPOCHS_FIT = 150
SMALL_FRAC = 0.15
skf5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
fit_hist, fit_rows = {n: [] for n in CONFIGS}, []
rng = np.random.RandomState(SEED)
for fold, (tr, va) in enumerate(skf5.split(X_train, y_train), 1):
    for name, cfg in CONFIGS.items():
        tr_use = tr
        if name == "Overfit model":
            tr_use, _ = train_test_split(tr, train_size=SMALL_FRAC, stratify=y_train[tr], random_state=SEED)
        model, scaler, h = train_with_history(X_train[tr_use], y_train[tr_use],
                                              X_train[va], y_train[va], cfg, EPOCHS_FIT)
        fit_hist[name].append(h)
        pred_tr = model.predict(scaler.transform(X_train[tr_use]))
        pred_va = model.predict(scaler.transform(X_train[va]))
        fit_rows.append({"Model": name, "Fold": fold, "Eğitim örn.": len(tr_use),
                         "Eğitim F1": f1_score(y_train[tr_use], pred_tr, average="macro"),
                         "Doğrulama F1": f1_score(y_train[va], pred_va, average="macro")})

fit_df = pd.DataFrame(fit_rows)
fit_sum = fit_df.groupby("Model")[["Eğitim örn.", "Eğitim F1", "Doğrulama F1"]].mean()
fit_sum["Fark (Eğitim − Doğrulama)"] = fit_sum["Eğitim F1"] - fit_sum["Doğrulama F1"]
fit_sum = fit_sum.loc[list(CONFIGS)]
fit_sum.to_csv(f"{OUT}/underfit_overfit_ozet.csv")
print(fit_sum.round(4).to_string())

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
ep = np.arange(1, EPOCHS_FIT+1)
for c, name in enumerate(CONFIGS):
    for r, (key, title) in enumerate([("loss", "Kayıp"), ("acc", "Doğruluk")]):
        ax = axes[r, c]
        for split, col, lab in [("train", "#4C72B0", "Eğitim"), ("val", "#C44E52", "Doğrulama")]:
            arr = np.stack([h[f"{split}_{key}"] for h in fit_hist[name]])
            ax.plot(ep, arr.mean(0), color=col, label=lab)
            ax.fill_between(ep, arr.mean(0)-arr.std(0), arr.mean(0)+arr.std(0), color=col, alpha=0.2)
        if key == "loss":
            vl = np.stack([h["val_loss"] for h in fit_hist[name]]).mean(0)
            ax.axvline(vl.argmin()+1, ls="--", color="gray", lw=1)
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.02)
        ax.set_title(f"{name} — {title}"); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
plt.suptitle("Underfit / Uygun / Overfit modellerin eğitim eğrileri (5-fold ortalaması; kesikli çizgi: en düşük doğrulama kaybı)")
plt.tight_layout(); plt.savefig(f"{OUT}/06_underfit_overfit_egitim_egrileri.png"); plt.show()

for name in CONFIGS:
    vl = np.stack([h["val_loss"] for h in fit_hist[name]]).mean(0)
    print(f"{name}: en düşük doğrulama kaybı {vl.min():.4f} (epoch {vl.argmin()+1}), son epoch {vl[-1]:.4f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, name in zip(axes, CONFIGS):
    sizes, tr, va = lc(CONFIGS[name], 5)
    for arr, col, lab in [(tr, "#4C72B0", "Eğitim F1"), (va, "#C44E52", "Doğrulama F1")]:
        ax.plot(sizes, arr.mean(1), "o-", color=col, label=lab)
        ax.fill_between(sizes, arr.mean(1)-arr.std(1), arr.mean(1)+arr.std(1), color=col, alpha=0.2)
    ax.set_title(f"{name} — öğrenme eğrisi (5-fold)"); ax.set_xlabel("Eğitim örneği sayısı")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
axes[0].set_ylabel("F1 (macro)")
plt.tight_layout(); plt.savefig(f"{OUT}/07_underfit_overfit_ogrenme_egrisi.png"); plt.show()

# %% 8. Son model ve test seti değerlendirmesi
# Uygun model, eğitim verisinin tamamı (%80) ile eğitilir ve daha önce hiç kullanılmamış %20'lik test setinde değerlendirilir.

# %%
final_model = make_pipeline(StandardScaler(), make_mlp(CONFIGS["Uygun model"], max_iter=EPOCHS))
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)
test_m = metrics(y_test, y_pred)
pd.Series(test_m).to_csv(f"{OUT}/test_sonuclari.csv")
print({k: round(v, 4) for k, v in test_m.items()})
print(classification_report(y_test, y_pred, digits=4))
joblib.dump(final_model, f"{OUT}/egitilmis_model.joblib")
print("Model kaydedildi:", f"{OUT}/egitilmis_model.joblib")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
plt.xlabel("Tahmin"); plt.ylabel("Gerçek"); plt.title("Test seti karmaşıklık matrisi")
plt.tight_layout(); plt.savefig(f"{OUT}/08_karmasiklik_matrisi.png"); plt.show()

wrong = np.where(y_pred != y_test)[0]
n = min(10, len(wrong))
if n:
    fig, axes = plt.subplots(1, n, figsize=(1.3*n, 1.9))
    for ax, i in zip(np.atleast_1d(axes), wrong[:n]):
        ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r"); ax.axis("off")
        ax.set_title(f"G:{y_test[i]} T:{y_pred[i]}", fontsize=8)
    plt.suptitle("Yanlış sınıflandırılan örnekler (G: gerçek, T: tahmin)", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{OUT}/09_yanlis_ornekler.png"); plt.show()
print("Yanlış sınıflandırılan test örneği:", len(wrong), "/", len(y_test))

# %% 9. Klasik makine öğrenmesi modelleriyle karşılaştırma
# Aynı 3, 5 ve 8 katlı çapraz doğrulama ile macro F1 skorları.

# %%
models = {
    "MLP (bu çalışma)": make_pipeline(StandardScaler(), make_mlp(CONFIGS["Uygun model"], max_iter=EPOCHS)),
    "Lojistik Regresyon": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "SVM (RBF)": make_pipeline(StandardScaler(), SVC()),
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
}
cmp = {}
for name, mdl in models.items():
    cmp[name] = {}
    for k in K_VALUES:
        s = cross_validate(mdl, X_train, y_train, scoring="f1_macro", n_jobs=-1,
                           cv=StratifiedKFold(k, shuffle=True, random_state=SEED))["test_score"]
        cmp[name][f"{k}-fold F1"] = f"{s.mean():.4f} ± {s.std():.4f}"
cmp_df = pd.DataFrame(cmp).T
cmp_df.to_csv(f"{OUT}/model_karsilastirma.csv")
print(cmp_df.to_string())

# %% 10. Sonuç
# - Model 3, 5 ve 8 katlı çapraz doğrulamada birbirine çok yakın ve yüksek F1 skorları vermiştir; k arttıkça her fold'daki eğitim verisi arttığı için ortalama hafifçe artar, ancak doğrulama kısmı küçüldüğünden fold'lar arası varyans büyür.
# - Eğitim eğrilerinde eğitim ve doğrulama eğrilerinin birbirine yakın seyretmesi, uygun modelin aşırı öğrenmediğini gösterir.
# - Underfit modelde iki eğri de düşük kalır (yüksek yanlılık); overfit modelde eğitim başarısı %100'e ulaşırken doğrulama kaybı yükselir (yüksek varyans).
# - Öğrenme eğrisi, daha fazla veri ile doğrulama başarısının arttığını ve eğitim–doğrulama farkının kapandığını gösterir.
# Ayrıntılı sayısal sonuçlar `sonuclar/` klasöründeki CSV dosyalarında, grafikler PNG olarak kaydedilmiştir.
