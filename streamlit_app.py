"""Aplikasi web prediksi kurs USD/IDR (JISDOR) berbasis Streamlit.
Jalankan lokal: streamlit run streamlit_app.py
Deploy: Streamlit Community Cloud (Main file path: streamlit_app.py)
"""
from datetime import datetime, timedelta
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mesin import Mesin
from praproses import DIR, FITUR, baca_jisdor, buat_xy, perbaiki_ohlc

OHLC = ["Open", "High", "Low", "Close"]
BIRU = "#2a78d6"
ORANYE = "#eb6834"

st.set_page_config(
    page_title="Prediksi Kurs USD/IDR (JISDOR)",
    page_icon="💱",
    layout="wide",
)


def fmt_id(x: float, dec: int = 2) -> str:
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def rp(x: float, dec: int = 2) -> str:
    return f"Rp{fmt_id(x, dec)}"


def hari_bursa_berikutnya(tgl_str: str) -> str:
    d = datetime.strptime(tgl_str, "%Y-%m-%d").date() + timedelta(days=1)
    while d.weekday() >= 5:  # lewati Sabtu & Minggu
        d += timedelta(days=1)
    return d.strftime("%Y-%m-%d")


@st.cache_resource
def muat_mesin():
    return Mesin()


@st.cache_data
def muat_data_awal():
    meta = json.loads((DIR / "model" / "meta.json").read_text(encoding="utf-8"))
    jisdor = baca_jisdor().sort_values("Date").reset_index(drop=True)
    mentah = pd.read_csv(DIR / "data" / "1_dataset_mentah_gabungan_usdidr.csv", parse_dates=["Date"])

    # Cari tanggal terakhir yang tersedia di kedua dataset agar aman dari IndexError
    gabung = jisdor.merge(mentah[["Date"] + OHLC], on="Date", how="inner").sort_values("Date")
    t = gabung.iloc[-1]
    manual = {
        "Kurs_JISDOR": float(t["Kurs_JISDOR"]),
        **{c: float(t[c]) for c in OHLC},
        "MA_5_JISDOR": float(jisdor["Kurs_JISDOR"].tail(5).mean()),
    }
    jisdor5 = jisdor.tail(5).copy().reset_index(drop=True)
    eksperimen = pd.read_csv(DIR / "hasil" / "eksperimen.csv")
    pembanding = pd.read_csv(DIR / "hasil" / "pembanding.csv")
    uji = pd.read_csv(DIR / "hasil" / "prediksi_uji.csv")
    riwayat = pd.read_csv(DIR / "hasil" / "riwayat_training.csv")
    pengujian = pd.read_csv(DIR / "hasil" / "pengujian_aplikasi.csv")
    return {
        "meta": meta,
        "jisdor": jisdor,
        "jisdor5": jisdor5,
        "manual": manual,
        "tanggal_manual": t["Date"].strftime("%Y-%m-%d"),
        "eksperimen": eksperimen,
        "pembanding": pembanding,
        "uji": uji,
        "riwayat": riwayat,
        "pengujian": pengujian,
    }


def ambil_yahoo():
    import yfinance as yf
    d = yf.download("IDR=X", period="1mo", interval="1d", auto_adjust=False, progress=False)
    if d.empty:
        raise RuntimeError("Yahoo Finance tidak mengembalikan data.")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d[OHLC].dropna()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    hari_ini = pd.Timestamp(datetime.now(ZoneInfo("Asia/Jakarta")).date())
    d = d[d.index < hari_ini]
    return {k.strftime("%Y-%m-%d"): {c: float(v[c]) for c in OHLC} for k, v in d.iterrows()}


def jalankan_prediksi(mesin: Mesin, meta: dict, nilai: dict):
    if not all(np.isfinite(v) and v > 0 for v in nilai.values()):
        return None, "Semua nilai fitur harus berupa angka positif."
    if nilai["High"] < nilai["Low"]:
        return None, "High tidak boleh lebih kecil dari Low."

    asli = pd.DataFrame([nilai])[FITUR]
    pakai = perbaiki_ohlc(asli)
    hasil = float(mesin.prediksi_df(pakai, meta["pendekatan"])[0])
    selisih = hasil - nilai["Kurs_JISDOR"]
    arah = (
        "Naik (Rupiah melemah)" if selisih > 0.5
        else "Turun (Rupiah menguat)" if selisih < -0.5
        else "Relatif tetap"
    )
    luar_rentang = [
        c for c in FITUR
        if not meta["rentang"][c][0] <= nilai[c] <= meta["rentang"][c][1]
    ]
    norm = mesin.normalisasi(buat_xy(pakai, meta["pendekatan"])[0]).round(4).ravel().tolist()
    return {
        "prediksi": hasil,
        "dasar": nilai["Kurs_JISDOR"],
        "selisih": selisih,
        "persen": selisih / nilai["Kurs_JISDOR"] * 100,
        "arah": arah,
        "luar_rentang": luar_rentang,
        "disesuaikan": not pakai[OHLC].equals(asli[OHLC]),
        "fitur": {c: float(pakai[c].iloc[0]) for c in FITUR},
        "normalisasi": norm,
    }, None


# --- Muat model & data ---
mesin = muat_mesin()
A = muat_data_awal()
meta = A["meta"]

# --- Header Banner ---
st.markdown(
    """
    <div style="background:linear-gradient(120deg,#0f2f66 0%,#2a78d6 60%,#4aa3f0 100%);
                color:#fff;padding:22px 28px;border-radius:14px;margin-bottom:18px;">
        <h2 style="margin:0;color:#fff;">💱 Prediksi Kurs USD/IDR (JISDOR)</h2>
        <p style="margin:6px 0 0;color:#d6e8ff;font-size:0.95rem;">
            Backpropagation Neural Network · prediksi satu hari bursa ke depan · Tugas Project 3 Data Sains<br>
            JISDOR = Jakarta Interbank Spot Dollar Rate, kurs acuan rupiah terhadap dolar AS dari Bank Indonesia
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Input ---
with st.sidebar:
    st.header("Input Data")
    mode = st.radio("Mode Input", ["Otomatis (Yahoo Finance)", "Manual"], horizontal=True)

    if "hasil_prediksi" not in st.session_state:
        st.session_state["hasil_prediksi"] = None

    if mode == "Otomatis (Yahoo Finance)":
        st.caption("1. Lima kurs JISDOR terakhir (nilai awal dari file BI di dataset):")
        j5_input = []
        for idx, row in A["jisdor5"].iterrows():
            c1, c2 = st.columns([1.15, 1])
            tgl_val = c1.date_input(
                f"Tgl {idx + 1}",
                value=row["Date"].date(),
                key=f"j5_tgl_{idx}",
                label_visibility="collapsed",
            )
            kurs_val = c2.number_input(
                f"Kurs {idx + 1}",
                value=float(row["Kurs_JISDOR"]),
                step=1.0,
                format="%.2f",
                key=f"j5_kurs_{idx}",
                label_visibility="collapsed",
            )
            j5_input.append({"t": tgl_val.strftime("%Y-%m-%d"), "k": float(kurs_val)})

        st.caption("2. Harga pasar spot (Yahoo Finance IDR=X)")
        if st.button("Tarik Data Pasar Terbaru & Prediksi", type="primary", use_container_width=True):
            tgl_list = [x["t"] for x in j5_input]
            if len(set(tgl_list)) < 5 or any(tgl_list[i] <= tgl_list[i - 1] for i in range(1, 5)):
                st.error("Isi kelima baris JISDOR dengan tanggal berbeda dan berurutan dari terlama.")
            elif any(x["k"] <= 0 for x in j5_input):
                st.error("Semua nilai kurs JISDOR harus positif.")
            else:
                with st.spinner("Mengambil data pasar terbaru dari Yahoo Finance..."):
                    try:
                        yahoo = ambil_yahoo()
                        t_akhir = j5_input[-1]["t"]
                        if t_akhir not in yahoo:
                            terbaru = max(yahoo.keys()) if yahoo else "-"
                            st.warning(
                                f"Yahoo tidak memiliki data untuk {t_akhir}. "
                                f"Tanggal Yahoo terbaru: {terbaru}. Samakan tanggal JISDOR atau gunakan mode Manual."
                            )
                        else:
                            fitur = {
                                "Kurs_JISDOR": j5_input[-1]["k"],
                                "MA_5_JISDOR": sum(x["k"] for x in j5_input) / 5.0,
                                **yahoo[t_akhir],
                            }
                            res, err = jalankan_prediksi(mesin, meta, fitur)
                            if err:
                                st.error(err)
                            else:
                                res["tgl_dasar"] = t_akhir
                                res["riwayat_input"] = j5_input
                                st.session_state["hasil_prediksi"] = res
                                st.success(f"Data pasar {t_akhir} berhasil diambil.")
                    except Exception as e:
                        st.error(f"Gagal mengambil data Yahoo Finance: {e}. Gunakan mode Manual.")
    else:
        st.caption(f"Nilai awal: data {A['tanggal_manual']}.")
        manual_in = {}
        for c in FITUR:
            manual_in[c] = st.number_input(
                c,
                value=float(round(A["manual"][c], 2)),
                step=10.0,
                format="%.2f",
                key=f"man_{c}",
            )
        if st.button("Prediksi", type="primary", use_container_width=True):
            res, err = jalankan_prediksi(mesin, meta, manual_in)
            if err:
                st.error(err)
            else:
                res["tgl_dasar"] = A["tanggal_manual"]
                res["riwayat_input"] = [{"t": A["tanggal_manual"], "k": manual_in["Kurs_JISDOR"]}]
                st.session_state["hasil_prediksi"] = res

# --- Tabs Utama ---
tab1, tab2, tab3 = st.tabs(["Prediksi", "Model & Evaluasi", "Data & Pengujian"])

with tab1:
    h = st.session_state.get("hasil_prediksi")
    if h is None:
        st.info("Tekan **Tarik Data Pasar Terbaru & Prediksi** di panel kiri, atau pilih mode **Manual** lalu tekan **Prediksi**.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediksi JISDOR (t+1)", rp(h["prediksi"], 2))
        c2.metric("Kurs Hari Dasar", rp(h["dasar"], 2))
        tanda = "+" if h["selisih"] >= 0 else "-"
        c3.metric(
            "Perubahan",
            f"{tanda}{rp(abs(h['selisih']), 2)}",
            f"{h['persen']:+.3f}%",
            delta_color="inverse",
        )

        tb = hari_bursa_berikutnya(h["tgl_dasar"])
        st.markdown(
            f"**Arah:** {h['arah']}  \n"
            f"**Hari dasar:** `{h['tgl_dasar']}` · **Hari bursa berikutnya (perkiraan):** `{tb}`"
        )

        # Grafik tren 60 hari terakhir + titik prediksi
        hist = A["jisdor"].tail(60).copy()
        peta = {d.strftime("%Y-%m-%d"): float(k) for d, k in zip(hist["Date"], hist["Kurs_JISDOR"])}
        for item in h.get("riwayat_input", []):
            peta[item["t"]] = item["k"]
        x_hist = sorted(peta.keys())
        y_hist = [peta[t] for t in x_hist]

        fig_tren = go.Figure()
        fig_tren.add_trace(go.Scatter(
            x=x_hist, y=y_hist, mode="lines", name="JISDOR historis",
            line=dict(color=BIRU, width=2),
        ))
        fig_tren.add_trace(go.Scatter(
            x=[x_hist[-1], tb], y=[y_hist[-1], h["prediksi"]],
            mode="lines", name="Menuju prediksi",
            line=dict(color=ORANYE, width=2, dash="dot"), hoverinfo="skip",
        ))
        fig_tren.add_trace(go.Scatter(
            x=[tb], y=[h["prediksi"]], mode="markers", name=f"Prediksi {tb}",
            marker=dict(color=ORANYE, size=12, line=dict(color="#fff", width=2)),
        ))
        fig_tren.update_layout(
            hovermode="x unified",
            yaxis_title="Rupiah per USD",
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", y=1.12),
            height=380,
        )
        st.subheader("Tren Kurs dan Titik Prediksi")
        st.plotly_chart(fig_tren, use_container_width=True)

        st.caption(
            f"Rata-rata galat pada data uji sekitar {rp(meta['metrik_uji']['MAE'], 0)}. "
            "Perubahan yang lebih kecil dari angka ini tidak dapat diandalkan. Bukan saran keuangan."
        )
        if h["luar_rentang"]:
            st.warning(f"Di luar rentang dataset, hasil kurang dapat dipercaya: {', '.join(h['luar_rentang'])}")
        if h["disesuaikan"]:
            st.warning("High/Low disesuaikan agar mencakup Open dan Close (aturan yang sama dengan preprocessing).")

        with st.expander("Nilai fitur yang diproses"):
            st.dataframe(pd.DataFrame([h["fitur"]]), use_container_width=True, hide_index=True)
            st.caption(f"Setelah normalisasi Min-Max: {h['normalisasi']}")

with tab2:
    s = meta["skenario"]
    m = meta["metrik_uji"]
    st.subheader("Model yang Digunakan")
    st.markdown(
        f"- **Metode:** Backpropagation Neural Network, `{s['nama']}`\n"
        f"- **Arsitektur:** `{meta['input_neuron']}` input → `{' → '.join(map(str, s['layer']))}` → `1` output\n"
        f"- **Aktivasi:** ReLU (hidden), Linear (output) · **Optimizer:** Adam · **Loss:** MSE\n"
        f"- **Learning rate:** `{s['lr']}` · **Batch size:** `{s['batch']}` · **Epoch:** maks `{s['epoch']}`, berjalan `{meta['epoch_jalan']}` (early stopping, patience 15)\n"
        f"- **Pendekatan:** memprediksi **perubahan** kurs; input berupa selisih Open, High, Low, Close, MA-5 terhadap JISDOR hari ini"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("MAE", rp(m["MAE"], 2))
    k2.metric("MSE (Rp²)", fmt_id(m["MSE"], 1))
    k3.metric("RMSE", rp(m["RMSE"], 2))
    k4.metric("MAPE", f"{fmt_id(m['MAPE'], 3)}%")
    k5.metric("R²", fmt_id(m["R2"], 4))

    st.subheader("Dataset, Fitur, dan Target")
    st.write(
        f"Sumber: **Bank Indonesia (JISDOR)** dan **Yahoo Finance (IDR=X)** · "
        f"periode **{meta['periode'][0]}** s.d. **{meta['periode'][1]}** · **{meta['data']['baris_bersih']}** baris bersih."
    )
    fitur_df = pd.DataFrame([
        {"Kode": "X1", "Variabel": "Kurs_JISDOR", "Peran": "Input", "Deskripsi": "Kurs referensi resmi Bank Indonesia hari ini"},
        {"Kode": "X2", "Variabel": "Open", "Peran": "Input", "Deskripsi": "Harga pembukaan pasar spot global hari ini"},
        {"Kode": "X3", "Variabel": "High", "Peran": "Input", "Deskripsi": "Harga tertinggi pasar spot global hari ini"},
        {"Kode": "X4", "Variabel": "Low", "Peran": "Input", "Deskripsi": "Harga terendah pasar spot global hari ini"},
        {"Kode": "X5", "Variabel": "Close", "Peran": "Input", "Deskripsi": "Harga penutupan pasar spot global hari ini"},
        {"Kode": "X6", "Variabel": "MA_5_JISDOR", "Peran": "Input", "Deskripsi": "Rata-rata bergerak 5 kurs JISDOR terakhir"},
        {"Kode": "Y", "Variabel": "Target_JISDOR_Next", "Peran": "Target", "Deskripsi": "Kurs JISDOR satu hari bursa berikutnya (t+1)"},
    ])
    st.dataframe(fitur_df, use_container_width=True, hide_index=True)

    st.subheader("Hasil Eksperimen (Rata-rata 5 Seed)")
    st.caption("Model dipilih berdasarkan RMSE validasi terkecil, bukan dari data uji.")
    st.dataframe(A["eksperimen"].round(4), use_container_width=True, hide_index=True)

    st.subheader("Perbandingan dengan Metode Sederhana (Data Uji)")
    st.dataframe(A["pembanding"].round(4), use_container_width=True, hide_index=True)
    st.info("Ketiga metode hasilnya hampir sama. BPNN tidak terbukti lebih unggul secara berarti daripada menganggap kurs besok sama dengan hari ini.")

    st.subheader("Loss Selama Training (Skala Ternormalisasi)")
    riw = A["riwayat"]
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=riw["epoch"] + 1, y=riw["loss"], mode="lines", name="Latih", line=dict(color=BIRU, width=2)))
    fig_loss.add_trace(go.Scatter(x=riw["epoch"] + 1, y=riw["val_loss"], mode="lines", name="Validasi", line=dict(color=ORANYE, width=2)))
    fig_loss.update_layout(hovermode="x unified", xaxis_title="Epoch", yaxis_title="MSE", height=340, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_loss, use_container_width=True)

with tab3:
    st.subheader("Aktual vs Prediksi pada Data Uji (334 Hari Bursa)")
    uji = A["uji"]
    fig_uji = go.Figure()
    fig_uji.add_trace(go.Scatter(x=uji["Tanggal_input"], y=uji["Aktual_besok"], mode="lines", name="Aktual (t+1)", line=dict(color=BIRU, width=2)))
    fig_uji.add_trace(go.Scatter(x=uji["Tanggal_input"], y=uji["Prediksi_BPNN"], mode="lines", name="Prediksi BPNN", line=dict(color=ORANYE, width=2)))
    fig_uji.update_layout(hovermode="x unified", yaxis_title="Rupiah per USD", height=360, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_uji, use_container_width=True)
    st.dataframe(uji.iloc[::-1].round(2), use_container_width=True, hide_index=True, height=320)

    st.subheader("Kurs JISDOR Historis")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=A["jisdor"]["Date"], y=A["jisdor"]["Kurs_JISDOR"], mode="lines", name="JISDOR", line=dict(color=BIRU, width=2)))
    fig_hist.update_layout(hovermode="x unified", yaxis_title="Rupiah per USD", height=340, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Ringkasan Preprocessing & Pengujian")
    d = meta["data"]
    st.markdown(
        f"- Baris hasil penggabungan (*inner join*): **{d['baris_gabungan']}**, nilai kosong: **{d['missing']}**, duplikat: **{d['duplikat']}**\n"
        f"- Baris OHLC tidak konsisten yang diperbaiki: **{d['ohlc_diperbaiki']}**\n"
        f"- Baris bersih: **{d['baris_bersih']}** → latih **{d['latih']}**, validasi **{d['validasi']}**, uji **{d['uji']}** (kronologis, tanpa acak)"
    )
    st.dataframe(A["pengujian"], use_container_width=True, hide_index=True)
