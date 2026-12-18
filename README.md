# Aplikasi Prediksi Kurs USD/IDR (JISDOR) dengan BPNN

## Cara menjalankan (Windows, Python 3.14 atau 3.11-3.13)
Buka terminal di dalam folder ini (yang berisi `app.py`), lalu:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python app.py

Browser terbuka otomatis di http://127.0.0.1:5000. Hentikan dengan Ctrl+C.
Aplikasi **tidak memerlukan TensorFlow**: bobot model hasil training disimpan di `model/bobot.npz`
dan dihitung dengan NumPy (hasilnya sama dengan Keras, selisih < 0,0001 Rp).

Melatih ulang (opsional): `python -m pip install -r requirements-train.txt` lalu `python train.py` (sekitar 5 menit).
Pengujian otomatis: `python uji_aplikasi.py`.

## Isi folder
- `app.py` server web (Flask), `templates/index.html` tampilan, `static/` pustaka grafik
- `mesin.py` inferensi NumPy, `praproses.py` preprocessing, `train.py` training, `uji_aplikasi.py` pengujian
- `data/` dataset, `model/` model dan bobot, `hasil/` tabel eksperimen, prediksi, pengujian, screenshot

## Perbedaan dengan dokumen rancangan (perbarui laporan)
1. Model terpilih memprediksi **perubahan** kurs, lalu ditambahkan ke JISDOR hari ini.
2. Neuron input model terpilih **5**: Open, High, Low, Close, MA-5 masing-masing dikurangi JISDOR.
   Pengguna tetap memasukkan 6 fitur.
3. Data: latih 1.134, validasi 199, uji 334. Latih+validasi = 80% pertama.
4. Early stopping (patience 15) dipakai di ketiga skenario.
5. 122 baris dengan High/Low tidak konsisten diperbaiki: High = maksimum, Low = minimum dari OHLC.
6. Tiap skenario dilatih 5 seed; tabel eksperimen berisi rata-rata. Model aplikasi adalah seed median
   menurut RMSE validasi, sehingga metriknya sedikit berbeda dari rata-rata.

## Keterbatasan
BPNN terpilih setara dengan tebakan "besok = hari ini" (lihat `hasil/pembanding.csv`).
Pengambilan data Yahoo Finance diuji dengan data simulasi, belum dengan koneksi langsung.
