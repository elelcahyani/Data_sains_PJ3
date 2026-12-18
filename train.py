"""Latih 3 skenario BPNN, bandingkan, dan simpan model terbaik.  Jalankan: python train.py"""
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from mesin import simpan_bobot
from praproses import DIR, FITUR, TARGET, siapkan_data, buat_xy, prediksi, baca_jisdor, perbaiki_ohlc

SKENARIO = [
    {"nama": "Model 1", "layer": [8], "lr": 0.01, "epoch": 100, "batch": 32},
    {"nama": "Model 2", "layer": [16, 8], "lr": 0.001, "epoch": 150, "batch": 32},
    {"nama": "Model 3", "layer": [32, 16, 8], "lr": 0.001, "epoch": 200, "batch": 16},
]
SEEDS = [0, 1, 2, 3, 4]


def metrik(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": mse ** 0.5,
            "MAPE": float(np.mean(np.abs((y - p) / y)) * 100), "R2": r2_score(y, p)}


df, info = siapkan_data()
n_train = int(len(df) * 0.8)
train, test = df.iloc[:n_train], df.iloc[n_train:]
n_val = int(len(train) * 0.15)  # 15% terakhir data latih, berurutan
fit, val = train.iloc[:-n_val], train.iloc[-n_val:]
info.update(latih=len(fit), validasi=len(val), uji=len(test))
print(info)
df.to_csv(DIR / "data" / "dataset_bersih_ohlc_diperbaiki.csv", index=False)

semua, simpanan = [], {}
for pendekatan in ["level", "perubahan"]:
    Xf, yf = buat_xy(fit, pendekatan)
    Xv, yv = buat_xy(val, pendekatan)
    sx, sy = MinMaxScaler().fit(Xf), MinMaxScaler().fit(yf)  # fit hanya data latih
    for s in SKENARIO:
        runs = []
        for seed in SEEDS:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = tf.keras.Sequential([tf.keras.layers.Input((Xf.shape[1],))]
                + [tf.keras.layers.Dense(n, activation="relu") for n in s["layer"]]
                + [tf.keras.layers.Dense(1, activation="linear")])
            model.compile(optimizer=tf.keras.optimizers.Adam(s["lr"]), loss="mse")
            stop = tf.keras.callbacks.EarlyStopping("val_loss", patience=15, restore_best_weights=True)
            h = model.fit(sx.transform(Xf), sy.transform(yf), epochs=s["epoch"], batch_size=s["batch"],
                          validation_data=(sx.transform(Xv), sy.transform(yv)), callbacks=[stop], verbose=0)
            mv = metrik(val[TARGET].to_numpy(), prediksi(val, model, sx, sy, pendekatan))
            mu = metrik(test[TARGET].to_numpy(), prediksi(test, model, sx, sy, pendekatan))
            runs.append((mv["RMSE"], seed, model, h.history, mu, mv))
        runs.sort(key=lambda r: r[0])
        med = runs[len(runs) // 2]  # wakil = seed median, bukan yang paling beruntung
        baris = {"Pendekatan": pendekatan, "Model": s["nama"], "Hidden": "-".join(map(str, s["layer"])),
                 "Learning rate": s["lr"], "Epoch maks": s["epoch"], "Epoch jalan": len(med[3]["loss"]),
                 "Batch": s["batch"], "RMSE validasi (rata2)": float(np.mean([r[0] for r in runs]))}
        for k in ["MAE", "MSE", "RMSE", "MAPE", "R2"]:
            baris[f"{k} uji"] = float(np.mean([r[4][k] for r in runs]))
        semua.append(baris)
        simpanan[(pendekatan, s["nama"])] = (med, sx, sy, s, Xf.shape[1])
        print(baris, flush=True)

tabel = pd.DataFrame(semua)
tabel.to_csv(DIR / "hasil" / "eksperimen.csv", index=False)
best = tabel.loc[tabel["RMSE validasi (rata2)"].idxmin()]
(med, sx, sy, s, n_in) = simpanan[(best["Pendekatan"], best["Model"])]
model, history = med[2], med[3]
model.save(DIR / "model" / "model_bpnn.h5")
joblib.dump(sx, DIR / "model" / "scaler_X.pkl")
joblib.dump(sy, DIR / "model" / "scaler_y.pkl")
simpan_bobot(model, sx, sy)  # untuk aplikasi tanpa TensorFlow
pd.DataFrame(history).to_csv(DIR / "hasil" / "riwayat_training.csv", index_label="epoch")

y = test[TARGET].to_numpy()
pred = prediksi(test, model, sx, sy, best["Pendekatan"])
lin = LinearRegression().fit(train[FITUR], train[TARGET]).predict(test[FITUR])
pembanding = {"BPNN terpilih": metrik(y, pred),
              "Naif (besok = hari ini)": metrik(y, test["Kurs_JISDOR"].to_numpy()),
              "Regresi linear": metrik(y, lin)}
pd.DataFrame(pembanding).T.to_csv(DIR / "hasil" / "pembanding.csv", index_label="Metode")
pd.DataFrame({"Tanggal_input": test["Date"], "Kurs_hari_ini": test["Kurs_JISDOR"],
              "Aktual_besok": y, "Prediksi_BPNN": pred, "Galat": y - pred}
             ).to_csv(DIR / "hasil" / "prediksi_uji.csv", index=False)
# rentang seluruh data, termasuk hari terakhir yang belum punya target
penuh = baca_jisdor().sort_values("Date")
mentah = pd.read_csv(DIR / "data" / "1_dataset_mentah_gabungan_usdidr.csv", parse_dates=["Date"])
penuh["MA_5_JISDOR"] = penuh["Kurs_JISDOR"].rolling(5).mean()
penuh = perbaiki_ohlc(penuh.merge(mentah[["Date", "Open", "High", "Low", "Close"]], on="Date").dropna())
rentang = {c: [float(penuh[c].min()), float(penuh[c].max())] for c in FITUR}
meta = {"pendekatan": best["Pendekatan"], "skenario": s, "input_neuron": n_in,
        "seed": med[1], "epoch_jalan": len(history["loss"]), "data": info,
        "metrik_uji": pembanding["BPNN terpilih"],
        "rentang": rentang,
        "periode": [str(df["Date"].min().date()), str(df["Date"].max().date())]}
(DIR / "model" / "meta.json").write_text(json.dumps(meta, indent=2))
print(tabel.to_string()); print(pd.DataFrame(pembanding).T.to_string()); print(json.dumps(meta, indent=2))
