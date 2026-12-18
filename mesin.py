"""Mesin inferensi BPNN murni NumPy (tanpa TensorFlow). Bobot hasil training Keras diekspor ke model/bobot.npz."""
import numpy as np
from praproses import DIR, buat_xy

BERKAS = DIR / "model" / "bobot.npz"


def simpan_bobot(model, sx, sy, path=BERKAS):
    w = model.get_weights()
    n = len(w) // 2
    d = {f"W{i}": w[2 * i] for i in range(n)}
    d.update({f"b{i}": w[2 * i + 1] for i in range(n)})
    np.savez(path, n_layer=n, sx_scale=sx.scale_, sx_min=sx.min_, sy_scale=sy.scale_, sy_min=sy.min_, **d)


class Mesin:
    def __init__(self, path=BERKAS):
        z = np.load(path)
        self.n = int(z["n_layer"])
        self.W = [z[f"W{i}"] for i in range(self.n)]
        self.b = [z[f"b{i}"] for i in range(self.n)]
        self.sxs, self.sxm, self.sys_, self.sym = z["sx_scale"], z["sx_min"], z["sy_scale"], z["sy_min"]

    def normalisasi(self, X):
        return np.asarray(X, float) * self.sxs + self.sxm

    def prediksi_df(self, df, pendekatan):
        a = self.normalisasi(buat_xy(df, pendekatan)[0])
        for i in range(self.n):
            a = a @ self.W[i] + self.b[i]
            if i < self.n - 1:
                a = np.maximum(a, 0.0)  # ReLU pada hidden layer, linear pada output
        hasil = ((a - self.sym) / self.sys_).ravel()
        return hasil + df["Kurs_JISDOR"].to_numpy(float) if pendekatan == "perubahan" else hasil
