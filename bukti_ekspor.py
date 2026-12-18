"""Bukti: hasil mesin NumPy sama dengan model Keras pada seluruh data uji."""
import json, joblib, numpy as np, pandas as pd, tensorflow as tf
from praproses import DIR, prediksi
from mesin import simpan_bobot, Mesin
meta = json.loads((DIR / "model" / "meta.json").read_text())
m = tf.keras.models.load_model(DIR / "model" / "model_bpnn.h5", compile=False)
sx, sy = joblib.load(DIR / "model" / "scaler_X.pkl"), joblib.load(DIR / "model" / "scaler_y.pkl")
simpan_bobot(m, sx, sy)
df = pd.read_csv(DIR / "data" / "dataset_bersih_ohlc_diperbaiki.csv", parse_dates=["Date"]).iloc[-334:]
a = prediksi(df, m, sx, sy, meta["pendekatan"]); b = Mesin().prediksi_df(df, meta["pendekatan"])
print("selisih maksimum (Rp):", float(np.abs(a - b).max()))
