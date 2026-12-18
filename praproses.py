"""Fungsi preprocessing yang dipakai bersama oleh train.py dan app.py."""
from pathlib import Path
import pandas as pd

DIR = Path(__file__).resolve().parent
FITUR = ["Kurs_JISDOR", "Open", "High", "Low", "Close", "MA_5_JISDOR"]
TARGET = "Target_JISDOR_Next"


def baca_jisdor():
    """Excel BI: buang baris judul, ubah '18.392,00' menjadi 18392.0."""
    x = pd.read_excel(DIR / "data" / "Informasi Kurs Jisdor.xlsx", header=None).iloc[5:, 1:3]
    x.columns = ["Date", "Kurs_JISDOR"]
    x["Date"] = pd.to_datetime(x["Date"], format="%m/%d/%Y %I:%M:%S %p")
    x["Kurs_JISDOR"] = (x["Kurs_JISDOR"].astype(str).str.replace(".", "", regex=False)
                        .str.replace(",", ".", regex=False).astype(float))
    return x


def perbaiki_ohlc(df):
    """High harus nilai tertinggi dan Low nilai terendah dari keempat harga."""
    df = df.copy()
    kolom = ["Open", "High", "Low", "Close"]
    tinggi, rendah = df[kolom].max(axis=1), df[kolom].min(axis=1)
    df["High"], df["Low"] = tinggi, rendah
    return df


def siapkan_data():
    yahoo = pd.read_csv(DIR / "data" / "1_dataset_mentah_gabungan_usdidr.csv", parse_dates=["Date"])
    yahoo = yahoo[["Date", "Open", "High", "Low", "Close"]]
    df = baca_jisdor().merge(yahoo, on="Date", how="inner")
    info = {"baris_gabungan": len(df), "missing": int(df.isna().sum().sum())}
    df = df.dropna()
    info["duplikat"] = int(df.duplicated("Date").sum())
    df = df.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    kolom = ["Open", "High", "Low", "Close"]
    salah = (df["High"] < df[kolom].max(axis=1) - 0.5) | (df["Low"] > df[kolom].min(axis=1) + 0.5)
    info["ohlc_diperbaiki"] = int(salah.sum())
    df = perbaiki_ohlc(df)
    df["MA_5_JISDOR"] = df["Kurs_JISDOR"].rolling(5).mean()
    df[TARGET] = df["Kurs_JISDOR"].shift(-1)
    df = df.dropna().reset_index(drop=True)
    info["baris_bersih"] = len(df)
    return df, info


def buat_xy(df, pendekatan):
    """'level': 6 fitur apa adanya. 'perubahan': selisih terhadap JISDOR hari ini."""
    if pendekatan == "level":
        return df[FITUR].to_numpy(float), df[[TARGET]].to_numpy(float) if TARGET in df else None
    j = df["Kurs_JISDOR"]
    X = df[FITUR[1:]].sub(j, axis=0).to_numpy(float)
    y = (df[TARGET] - j).to_numpy(float).reshape(-1, 1) if TARGET in df else None
    return X, y


def prediksi(df, model, sx, sy, pendekatan):
    X, _ = buat_xy(df, pendekatan)
    hasil = sy.inverse_transform(model.predict(sx.transform(X), verbose=0)).ravel()
    if pendekatan == "perubahan":
        hasil = hasil + df["Kurs_JISDOR"].to_numpy(float)
    return hasil
