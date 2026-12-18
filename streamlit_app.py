"""Aplikasi web prediksi kurs USD/IDR (JISDOR) berbasis Streamlit
dengan tema & tata letak selaras versi Flask (templates/index.html).
Jalankan lokal: streamlit run streamlit_app.py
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
NAVY = "#0f2f66"
ORANYE = "#eb6834"

st.set_page_config(
    page_title="Prediksi Kurs USD/IDR",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CSS Custom agar tampilan identik dengan versi Flask (index.html) ---
st.markdown(
    """
    <style>
    :root {
        --biru: #2a78d6;
        --navy: #0f2f66;
        --oranye: #eb6834;
        --bg: #f3f7fd;
        --panel: #dfeafa;
        --teks: #14233c;
        --abu: #5b6b84;
    }
    html, body, [class*="css"] {
        font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
        color: var(--teks);
    }
    .stApp {
        background-color: var(--bg);
    }
    /* Sidebar biru muda dengan garis kanan biru */
    section[data-testid="stSidebar"] {
        background-color: var(--panel);
        border-right: 3px solid var(--biru);
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label {
        color: var(--navy) !important;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] input {
        background-color: #ffffff !important;
        border: 1px solid #b8c9e4 !important;
        border-radius: 8px !important;
    }
    /* Tombol utama biru & tombol sekunder navy */
    div.stButton > button[kind="primary"] {
        background-color: var(--biru) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        padding: 0.6rem 1rem !important;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
    }
    div.stButton > button[kind="secondary"] {
        background-color: var(--navy) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        padding: 0.6rem 1rem !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        filter: brightness(1.12);
    }
    /* Banner utama */
    .banner {
        background: linear-gradient(120deg, #0f2f66 0%, #2a78d6 60%, #4aa3f0 100%);
        color: #fff;
        padding: 24px 30px;
        border-radius: 16px;
        margin-bottom: 18px;
        box-shadow: 0 6px 18px rgba(42, 120, 214, 0.25);
    }
    .banner h1 {
        margin: 0;
        font-size: 2rem;
        color: #fff !important;
        font-weight: 700;
    }
    .banner p {
        margin: 6px 0 0;
        color: #d6e8ff;
        font-size: 0.95rem;
    }
    /* Styling Tabs ala index.html */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 2px solid #cfdcf0;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: var(--abu);
        font-weight: 600;
        font-size: 0.96rem;
        padding: 10px 20px;
        border-radius: 10px 10px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background: var(--panel) !important;
        color: var(--biru) !important;
        border-bottom: 3px solid var(--biru) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    /* Kartu metrik (persis .kartu & .k di index.html) */
    .kartu {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 16px;
        margin: 8px 0 18px;
    }
    .k {
        background: #ffffff;
        border-left: 6px solid var(--biru);
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 2px 8px rgba(20, 35, 60, 0.08);
    }
    .k.utama {
        border-left-color: var(--oranye);
        background: linear-gradient(135deg, #ffffff 0%, #fff1ea 100%);
    }
    .k small {
        color: var(--abu);
        display: block;
        font-size: 0.85rem;
        margin-bottom: 2px;
    }
    .k b {
        font-size: 1.6rem;
        font-weight: 600;
        color: var(--teks);
    }
    .lencana {
        display: inline-block;
        margin-top: 6px;
        padding: 2px 10px;
        border-radius: 99px;
        font-size: 0.8rem;
        font-weight: 600;
        background: #fde8e8;
        color: #b3261e;
    }
    .lencana.turun {
        background: #e3f6e8;
        color: #1b7a3a;
    }
    /* Box info / warn / err / ok */
    .box-info {
        background: #e8f1fd;
        border-left: 5px solid var(--biru);
        padding: 12px 16px;
        border-radius: 8px;
        margin: 12px 0;
        color: var(--teks);
    }
    .box-warn {
        background: #fff7dc;
        border-left: 5px solid #d9a400;
        padding: 10px 14px;
        border-radius: 8px;
        margin: 10px 0;
        color: #7a5a00;
    }
    .box-err {
        background: #fde8e8;
        border-left: 5px solid #b3261e;
        padding: 10px 14px;
        border-radius: 8px;
        margin: 10px 0;
        color: #8a1c16;
    }
    .box-ok {
        background: #e3f6e8;
        border-left: 5px solid #1b7a3a;
        padding: 10px 14px;
        border-radius: 8px;
        margin: 10px 0;
        color: #14532d;
    }
    /* Heading navy & grafik dalam kartu putih */
    h2, h3 {
        color: var(--navy) !important;
    }
    div[data-testid="stPlotlyChart"] {
        background: #ffffff;
        border-radius: 12px;
        padding: 8px 10px;
        box-shadow: 0 2px 8px rgba(20, 35, 60, 0.08);
        margin-bottom: 12px;
    }
    .kecil {
        font-size: 0.83rem;
        color: var(--abu);
        margin-top: 4px;
    }
    /* Kurangi padding atas berlebih bawaan Streamlit */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_id(x: float, dec: int = 2) -> str:
    s = f"{x:,.{dec}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def rp(x: float, dec: int = 2) -> str:
    return f"Rp{fmt_id(x, dec)}"


def hari_bursa_berikutnya(tgl_str: str) -> str:
    d = datetime.strptime(tgl_str, "%Y-%m-%d").date() + timedelta(days=1)
    while d.weekday() >= 5:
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

# --- Banner Utama ---
st.markdown(
    """
    <div class="banner">
        <h1>💱 Prediksi Kurs USD/IDR (JISDOR)</h1>
        <p>Backpropagation Neural Network · prediksi satu hari bursa ke depan · Tugas Project 3 Data Sains</p>
        <p>JISDOR = Jakarta Interbank Spot Dollar Rate, kurs acuan rupiah terhadap dolar AS dari Bank Indonesia</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Input ---
with st.sidebar:
    st.markdown("## Input data")
    mode = st.radio("Mode", ["Otomatis", "Manual"], horizontal=True, label_visibility="collapsed")

    if "hasil_prediksi" not in st.session_state:
        st.session_state["hasil_prediksi"] = None
    if "status_yahoo" not in st.session_state:
        st.session_state["status_yahoo"] = None

    if mode == "Otomatis":
        st.markdown("**1. Lima kurs JISDOR terakhir**")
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

        st.markdown(
            '<div class="kecil">Nilai awal dari file BI di dataset. Perbarui dari situs BI bila sudah ada data baru.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**2. Harga pasar spot (Yahoo Finance)**")
        if st.button("Tarik Data Pasar Terbaru", type="secondary", use_container_width=True):
            tgl_list = [x["t"] for x in j5_input]
            if len(set(tgl_list)) < 5 or any(tgl_list[i] <= tgl_list[i - 1] for i in range(1, 5)):
                st.session_state["status_yahoo"] = (
                    "err",
                    "Isi kelima baris JISDOR dengan tanggal berbeda, berurutan dari terlama, dan kurs berupa angka.",
                )
            elif any(x["k"] <= 0 for x in j5_input):
                st.session_state["status_yahoo"] = ("err", "Semua nilai kurs JISDOR harus positif.")
            else:
                with st.spinner("Mengambil data..."):
                    try:
                        yahoo = ambil_yahoo()
                        t_akhir = j5_input[-1]["t"]
                        if t_akhir not in yahoo:
                            terbaru = max(yahoo.keys()) if yahoo else "-"
                            st.session_state["status_yahoo"] = (
                                "warn",
                                f"Yahoo tidak punya data {t_akhir}. Tanggal Yahoo terbaru: {terbaru}. "
                                "Samakan tanggal JISDOR atau pakai mode Manual.",
                            )
                        else:
                            fitur = {
                                "Kurs_JISDOR": j5_input[-1]["k"],
                                "MA_5_JISDOR": sum(x["k"] for x in j5_input) / 5.0,
                                **yahoo[t_akhir],
                            }
                            res, err = jalankan_prediksi(mesin, meta, fitur)
                            if err:
                                st.session_state["status_yahoo"] = ("err", err)
                            else:
                                res["tgl_dasar"] = t_akhir
                                res["riwayat_input"] = j5_input
                                st.session_state["hasil_prediksi"] = res
                                st.session_state["status_yahoo"] = ("ok", f"Data pasar {t_akhir} berhasil diambil.")
                    except Exception as e:
                        st.session_state["status_yahoo"] = (
                            "err",
                            f"Gagal mengambil data: {e}. Gunakan mode Manual.",
                        )

        if st.session_state["status_yahoo"]:
            jenis, pesan = st.session_state["status_yahoo"]
            st.markdown(f'<div class="box-{jenis}">{pesan}</div>', unsafe_allow_html=True)

    else:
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
                st.markdown(f'<div class="box-err">{err}</div>', unsafe_allow_html=True)
            else:
                res["tgl_dasar"] = A["tanggal_manual"]
                res["riwayat_input"] = [{"t": A["tanggal_manual"], "k": manual_in["Kurs_JISDOR"]}]
                st.session_state["hasil_prediksi"] = res
        st.markdown(f'<div class="kecil">Nilai awal: data {A["tanggal_manual"]}.</div>', unsafe_allow_html=True)

# --- Tabs Utama ---
tab1, tab2, tab3 = st.tabs(["Prediksi", "Model & Evaluasi", "Data & Pengujian"])

with tab1:
    h = st.session_state.get("hasil_prediksi")
    if h is None:
        st.markdown(
            '<div class="box-info">Tekan <b>Tarik Data Pasar Terbaru</b> di panel kiri, atau pakai mode <b>Manual</b> lalu tekan <b>Prediksi</b>.</div>',
            unsafe_allow_html=True,
        )
    else:
        naik = h["selisih"] >= 0
        tanda = "+" if naik else "−"
        cls_lencana = "" if naik else "turun"
        panah = "↑" if naik else "↓"
        tanda_pct = "+" if h["persen"] >= 0 else ""
        tb = hari_bursa_berikutnya(h["tgl_dasar"])

        st.markdown(
            f"""
            <div class="kartu">
                <div class="k utama">
                    <small>Prediksi JISDOR hari bursa berikutnya</small>
                    <b>{rp(h["prediksi"], 2)}</b>
                </div>
                <div class="k">
                    <small>Kurs hari dasar</small>
                    <b>{rp(h["dasar"], 2)}</b>
                </div>
                <div class="k">
                    <small>Perubahan</small>
                    <b>{tanda}{rp(abs(h["selisih"]), 2)}</b><br>
                    <span class="lencana {cls_lencana}">{panah} {tanda_pct}{fmt_id(h["persen"], 3)}%</span>
                </div>
            </div>
            <p>
                <b>Arah:</b> {h["arah"]}<br>
                <b>Hari dasar:</b> {h["tgl_dasar"]} · <b>Hari bursa berikutnya (perkiraan):</b> {tb}
            </p>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Tren kurs dan titik prediksi")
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
            margin=dict(l=60, r=20, t=20, b=40),
            legend=dict(orientation="h", y=1.14),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#ffffff",
            height=380,
        )
        st.plotly_chart(fig_tren, use_container_width=True)

        st.markdown(
            f'<p class="kecil">Rata-rata galat pada data uji sekitar {rp(meta["metrik_uji"]["MAE"], 0)}. '
            "Perubahan yang lebih kecil dari angka ini tidak dapat diandalkan. Bukan saran keuangan.</p>",
            unsafe_allow_html=True,
        )
        if h["luar_rentang"]:
            st.markdown(
                f'<div class="box-warn">Di luar rentang dataset, hasil kurang dapat dipercaya: {", ".join(h["luar_rentang"])}</div>',
                unsafe_allow_html=True,
            )
        if h["disesuaikan"]:
            st.markdown(
                '<div class="box-warn">High/Low disesuaikan agar mencakup Open dan Close (aturan yang sama dengan preprocessing).</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Nilai fitur yang diproses"):
            st.dataframe(pd.DataFrame([h["fitur"]]), use_container_width=True, hide_index=True)
            st.markdown(
                f'<p class="kecil">Setelah normalisasi Min-Max: [{", ".join(map(str, h["normalisasi"]))}]</p>',
                unsafe_allow_html=True,
            )

with tab2:
    s = meta["skenario"]
    m = meta["metrik_uji"]
    st.markdown("## Model yang digunakan")
    st.markdown(
        f"- **Metode:** Backpropagation Neural Network, {s['nama']}\n"
        f"- **Arsitektur:** {meta['input_neuron']} input → {' → '.join(map(str, s['layer']))} → 1 output\n"
        f"- **Aktivasi:** ReLU (hidden), Linear (output) · **Optimizer:** Adam · **Loss:** MSE\n"
        f"- **Learning rate:** {s['lr']} · **Batch size:** {s['batch']} · **Epoch:** maksimal {s['epoch']}, berjalan {meta['epoch_jalan']} (early stopping, patience 15)\n"
        f"- **Pendekatan:** memprediksi perubahan kurs; input berupa selisih Open, High, Low, Close, MA-5 terhadap JISDOR hari ini"
    )

    st.markdown(
        f"""
        <div class="kartu">
            <div class="k utama"><small>MAE</small><b>{rp(m["MAE"], 2)}</b></div>
            <div class="k"><small>MSE (Rp²)</small><b>{fmt_id(m["MSE"], 1)}</b></div>
            <div class="k"><small>RMSE</small><b>{rp(m["RMSE"], 2)}</b></div>
            <div class="k"><small>MAPE</small><b>{fmt_id(m["MAPE"], 3)}%</b></div>
            <div class="k"><small>R²</small><b>{fmt_id(m["R2"], 4)}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## Dataset, fitur, dan target")
    st.markdown(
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
    st.markdown(
        f'<p class="kecil">Ke-6 fitur diisi pengguna. Di dalam model, X2–X6 dikurangi X1 sehingga jaringan menerima {meta["input_neuron"]} neuron input dan memprediksi perubahan kurs. Prediksi akhir = Kurs_JISDOR + perubahan.</p>',
        unsafe_allow_html=True,
    )

    st.markdown("## Eksperimen")
    st.markdown(
        '<p class="kecil">Rata-rata dari 5 seed. Model dipilih dari RMSE validasi terkecil, bukan dari data uji. Baris oranye = model terpilih.</p>',
        unsafe_allow_html=True,
    )
    eks = A["eksperimen"].round(4)

    def sorot_terpilih(row):
        if row["Pendekatan"] == meta["pendekatan"] and row["Model"] == s["nama"]:
            return ["background-color: #fff1ea; font-weight: 600"] * len(row)
        return [""] * len(row)

    st.dataframe(eks.style.apply(sorot_terpilih, axis=1), use_container_width=True, hide_index=True)

    st.markdown("## Perbandingan dengan metode sederhana (data uji)")
    st.dataframe(A["pembanding"].round(4), use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="box-info">Ketiga metode hasilnya hampir sama. BPNN tidak terbukti lebih unggul secara berarti daripada menganggap kurs besok sama dengan hari ini.</div>',
        unsafe_allow_html=True,
    )

    st.markdown("## Loss selama training (skala ternormalisasi)")
    riw = A["riwayat"]
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(x=riw["epoch"] + 1, y=riw["loss"], mode="lines", name="Latih", line=dict(color=BIRU, width=2)))
    fig_loss.add_trace(go.Scatter(x=riw["epoch"] + 1, y=riw["val_loss"], mode="lines", name="Validasi", line=dict(color=ORANYE, width=2)))
    fig_loss.update_layout(
        hovermode="x unified", xaxis_title="Epoch", yaxis_title="MSE",
        margin=dict(l=60, r=20, t=20, b=40), legend=dict(orientation="h", y=1.12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff", height=360,
    )
    st.plotly_chart(fig_loss, use_container_width=True)

with tab3:
    st.markdown("## Aktual vs prediksi pada data uji")
    uji = A["uji"]
    fig_uji = go.Figure()
    fig_uji.add_trace(go.Scatter(x=uji["Tanggal_input"], y=uji["Aktual_besok"], mode="lines", name="Aktual (hari berikutnya)", line=dict(color=BIRU, width=2)))
    fig_uji.add_trace(go.Scatter(x=uji["Tanggal_input"], y=uji["Prediksi_BPNN"], mode="lines", name="Prediksi BPNN", line=dict(color=ORANYE, width=2)))
    fig_uji.update_layout(
        hovermode="x unified", yaxis_title="Rupiah per USD",
        margin=dict(l=60, r=20, t=20, b=40), legend=dict(orientation="h", y=1.12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff", height=360,
    )
    st.plotly_chart(fig_uji, use_container_width=True)
    st.markdown(
        '<p class="kecil">Sumbu tanggal adalah hari input. Perbesar grafik untuk melihat selisihnya. Diurutkan dari tanggal terbaru.</p>',
        unsafe_allow_html=True,
    )
    st.dataframe(uji.iloc[::-1].round(2), use_container_width=True, hide_index=True, height=340)

    st.markdown("## Kurs JISDOR historis")
    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=A["jisdor"]["Date"], y=A["jisdor"]["Kurs_JISDOR"], mode="lines", name="JISDOR", line=dict(color=BIRU, width=2)))
    fig_hist.update_layout(
        hovermode="x unified", yaxis_title="Rupiah per USD",
        margin=dict(l=60, r=20, t=20, b=40), legend=dict(orientation="h", y=1.12),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff", height=360,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.markdown("## Preprocessing & Pengujian Aplikasi")
    d = meta["data"]
    st.markdown(
        f"- Baris hasil penggabungan: **{d['baris_gabungan']}**, nilai kosong: **{d['missing']}**, duplikat: **{d['duplikat']}**\n"
        f"- Baris OHLC tidak konsisten yang diperbaiki: **{d['ohlc_diperbaiki']}**\n"
        f"- Baris bersih: **{d['baris_bersih']}** → latih **{d['latih']}**, validasi **{d['validasi']}**, uji **{d['uji']}** (berurutan, tanpa acak)"
    )
    st.dataframe(A["pengujian"], use_container_width=True, hide_index=True)
    st.markdown(
        'Sumber: <a href="https://www.bi.go.id/id/statistik/informasi-kurs/jisdor/default.aspx" target="_blank">Bank Indonesia JISDOR</a> · '
        '<a href="https://finance.yahoo.com/quote/IDR=X/history/" target="_blank">Yahoo Finance IDR=X</a>',
        unsafe_allow_html=True,
    )
