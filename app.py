"""Aplikasi web prediksi kurs JISDOR (Flask).  Jalankan: python app.py"""
import json
import threading
import webbrowser
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from mesin import Mesin
from praproses import DIR, FITUR, baca_jisdor, perbaiki_ohlc

OHLC = ["Open", "High", "Low", "Close"]
app = Flask(__name__)
app.json.sort_keys = False  # pertahankan urutan kolom tabel
meta = json.loads((DIR / "model" / "meta.json").read_text())
mesin = Mesin()
jisdor = baca_jisdor().sort_values("Date").reset_index(drop=True)
mentah = pd.read_csv(DIR / "data" / "1_dataset_mentah_gabungan_usdidr.csv", parse_dates=["Date"])
tabel = lambda f: pd.read_csv(DIR / "hasil" / f)


def tgl(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d").tolist()


def siapkan_awal():
    t = jisdor.iloc[-1]
    r = mentah[mentah["Date"] == t["Date"]].iloc[0]
    manual = {"Kurs_JISDOR": float(t["Kurs_JISDOR"]), **{c: float(r[c]) for c in OHLC},
              "MA_5_JISDOR": float(jisdor["Kurs_JISDOR"].tail(5).mean())}
    uji = pd.read_csv(DIR / "hasil" / "prediksi_uji.csv")
    riw = tabel("riwayat_training.csv")
    return {
        "meta": meta, "manual": manual, "tanggal_manual": t["Date"].strftime("%Y-%m-%d"),
        "jisdor5": [{"tanggal": d.strftime("%Y-%m-%d"), "kurs": float(k)}
                    for d, k in zip(jisdor["Date"].tail(5), jisdor["Kurs_JISDOR"].tail(5))],
        "eksperimen": tabel("eksperimen.csv").round(4).to_dict("records"),
        "pembanding": tabel("pembanding.csv").round(4).to_dict("records"),
        "uji": uji.round(2).to_dict("records"),
        "riwayat": {"epoch": (riw["epoch"] + 1).tolist(), "loss": riw["loss"].tolist(), "val_loss": riw["val_loss"].tolist()},
        "jisdor": {"x": tgl(jisdor["Date"]), "y": jisdor["Kurs_JISDOR"].tolist()},
    }


AWAL = siapkan_awal()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/awal")
def api_awal():
    return jsonify(AWAL)


@app.get("/api/yahoo")
def api_yahoo():
    """Ambil harga harian IDR=X dari Yahoo Finance; hari yang belum selesai dibuang."""
    try:
        import yfinance as yf
        d = yf.download("IDR=X", period="1mo", interval="1d", auto_adjust=False, progress=False)
        if d.empty:
            raise RuntimeError("Yahoo Finance tidak mengembalikan data")
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[OHLC].dropna()
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        d = d[d.index < pd.Timestamp(datetime.now(ZoneInfo("Asia/Jakarta")).date())]
        return jsonify({"data": {k.strftime("%Y-%m-%d"): {c: float(v[c]) for c in OHLC} for k, v in d.iterrows()}})
    except Exception as e:
        return jsonify({"error": str(e)}), 502


@app.post("/api/prediksi")
def api_prediksi():
    d = (request.get_json(silent=True) or {}).get("fitur", {})
    try:
        nilai = {c: float(d[c]) for c in FITUR}
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Keenam fitur harus diisi dengan angka."}), 400
    if not all(np.isfinite(v) and v > 0 for v in nilai.values()):
        return jsonify({"error": "Semua nilai harus berupa angka positif."}), 400
    if nilai["High"] < nilai["Low"]:
        return jsonify({"error": "High tidak boleh lebih kecil dari Low."}), 400
    asli = pd.DataFrame([nilai])[FITUR]
    pakai = perbaiki_ohlc(asli)
    hasil = float(mesin.prediksi_df(pakai, meta["pendekatan"])[0])
    selisih = hasil - nilai["Kurs_JISDOR"]
    arah = "Naik (Rupiah melemah)" if selisih > 0.5 else "Turun (Rupiah menguat)" if selisih < -0.5 else "Relatif tetap"
    from praproses import buat_xy
    return jsonify({
        "prediksi": hasil, "dasar": nilai["Kurs_JISDOR"], "selisih": selisih,
        "persen": selisih / nilai["Kurs_JISDOR"] * 100, "arah": arah,
        "luar_rentang": [c for c in FITUR if not meta["rentang"][c][0] <= nilai[c] <= meta["rentang"][c][1]],
        "disesuaikan": not pakai[OHLC].equals(asli[OHLC]),
        "fitur": {c: float(pakai[c].iloc[0]) for c in FITUR},
        "normalisasi": mesin.normalisasi(buat_xy(pakai, meta["pendekatan"])[0]).round(4).ravel().tolist(),
    })


if __name__ == "__main__":
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    print("Aplikasi berjalan di http://127.0.0.1:5000  (tekan Ctrl+C untuk berhenti)")
    app.run(host="127.0.0.1", port=5000, debug=False)
