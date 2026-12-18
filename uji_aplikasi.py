"""Pengujian otomatis aplikasi.  Jalankan: python uji_aplikasi.py"""
from unittest.mock import patch
import pandas as pd
from app import app, AWAL, meta
from mesin import Mesin
from praproses import DIR, FITUR

c = app.test_client()
hasil = []
catat = lambda n, ok, k="": hasil.append((n, "Lulus" if ok else "GAGAL", k))
f = dict(AWAL["manual"])

catat("Halaman utama terbuka", c.get("/").status_code == 200)
catat("Data awal tersedia (3 eksperimen + pembanding)", c.get("/api/awal").status_code == 200 and len(AWAL["eksperimen"]) == 6)
r = c.post("/api/prediksi", json={"fitur": f}); j = r.get_json()
catat("Prediksi manual berhasil", r.status_code == 200 and 10000 < j["prediksi"] < 30000, f"Rp{j['prediksi']:,.2f}")
catat("Prediksi sama dengan hasil training", abs(j["prediksi"] - float(Mesin().prediksi_df(pd.DataFrame([f])[FITUR], meta["pendekatan"])[0])) < 1e-6)
catat("High < Low ditolak", c.post("/api/prediksi", json={"fitur": {**f, "High": 10000, "Low": 19000}}).status_code == 400)
catat("Input kosong/huruf ditolak", c.post("/api/prediksi", json={"fitur": {**f, "Open": "abc"}}).status_code == 400)
catat("Nilai negatif ditolak", c.post("/api/prediksi", json={"fitur": {**f, "Close": -5}}).status_code == 400)
catat("Peringatan di luar rentang", "Kurs_JISDOR" in c.post("/api/prediksi", json={"fitur": {**f, "Kurs_JISDOR": 25000}}).get_json()["luar_rentang"])
catat("High/Low otomatis disesuaikan", c.post("/api/prediksi", json={"fitur": {**f, "Close": f["High"] + 50}}).get_json()["disesuaikan"])
palsu = pd.DataFrame([[18400.0, 18430.0, 18390.0, 18410.0]], columns=["Open", "High", "Low", "Close"], index=pd.to_datetime(["2026-12-04"]))
with patch("yfinance.download", return_value=palsu):
    y = c.get("/api/yahoo"); catat("Ambil Yahoo (disimulasikan)", y.status_code == 200 and "2026-12-04" in y.get_json()["data"])
with patch("yfinance.download", return_value=pd.DataFrame()):
    catat("Gagal ambil Yahoo ditangani", c.get("/api/yahoo").status_code == 502)
t = pd.DataFrame(hasil, columns=["Skenario uji", "Status", "Keterangan"])
t.to_csv(DIR / "hasil" / "pengujian_aplikasi.csv", index=False); print(t.to_string(index=False))
