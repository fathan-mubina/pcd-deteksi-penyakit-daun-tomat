import os
import sys
import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "svm_tomat_final.joblib"
RANDOM_STATE = 42            # harus sama dengan di notebook
K_OOD, PERSENTIL_OOD = 5, 99
BAND = 10                    # lebar bingkai pinggir (piksel) untuk statistik latar


def fitur_tepi_lab(img_bgr, b=BAND):
    """Median dan std kanal Lab pada bingkai pinggir gambar -> 6 fitur (HARUS sama dengan app.py)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                         lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    return np.concatenate([np.median(px, axis=0), px.std(axis=0)])


def hitung_tepi(path, img_size):
    img = cv2.imread(path)
    if img is None:
        return None
    return fitur_tepi_lab(cv2.resize(img, tuple(img_size)))


def jarak_knn(Z_ref, Z, k, dari_data_acuan=False):
    """Jarak ke tetangga ke-k. Untuk data acuan sendiri, tetangga ke-0 (dirinya) dilewati."""
    n = k + 1 if dari_data_acuan else k
    return NearestNeighbors(n_neighbors=n).fit(Z_ref).kneighbors(Z)[0][:, -1]


def main():
    bundle = joblib.load(MODEL_PATH)
    metode = bundle.get("metode_mask", "otsu_s" if bundle.get("segmentasi", True) else "none")
    img_size = bundle.get("img_size", (256, 256))
    cache = f"fitur_{metode}.npz"
    if not os.path.exists(cache):
        sys.exit(f"Cache fitur '{cache}' tidak ditemukan. Jalankan notebook sampai sel 'Bangun dataset fitur' "
                 f"dengan METODE_MASK = \"{metode}\".")

    d = np.load(cache)
    X, y, sumber = d["X"], d["y"], list(d["sumber"])
    if not os.path.exists(sumber[0]):
        sys.exit(f"File gambar '{sumber[0]}' tidak ditemukan. Jalankan skrip ini dari folder proyek "
                 "(folder yang berisi dataset), bukan dari folder lain.")

    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    model = bundle["model"]
    print(f"Metode mask model: {metode} | akurasi uji model: {model.score(X[idx_test], y[idx_test]):.4f} "
          "(harus sama dengan hasil notebook; kalau berbeda, cache/pembagian data tidak cocok)")

    # --- 1) Jarak fitur daun ---
    Zf_train = model[0].transform(X[idx_train]).astype(np.float32)
    Zf_test = model[0].transform(X[idx_test]).astype(np.float32)
    amb_f = float(np.percentile(jarak_knn(Zf_train, Zf_train, K_OOD, True), PERSENTIL_OOD))
    d_f_test = jarak_knn(Zf_train, Zf_test, K_OOD)

    # --- 2) Jarak latar belakang (statistik pinggir gambar) ---
    print("Menghitung statistik latar untuk semua gambar ...")
    T = Parallel(n_jobs=-1)(delayed(hitung_tepi)(p, img_size) for p in sumber)
    if any(t is None for t in T):
        sys.exit("Ada gambar yang tidak terbaca saat menghitung statistik latar.")
    T = np.array(T, dtype=np.float32)
    scaler_t = StandardScaler().fit(T[idx_train])
    Zt_train = scaler_t.transform(T[idx_train]).astype(np.float32)
    Zt_test = scaler_t.transform(T[idx_test]).astype(np.float32)
    amb_t = float(np.percentile(jarak_knn(Zt_train, Zt_train, K_OOD, True), PERSENTIL_OOD))
    d_t_test = jarak_knn(Zt_train, Zt_test, K_OOD)

    print(f"Ambang jarak fitur daun (persentil {PERSENTIL_OOD}): {amb_f:.2f}")
    print(f"Ambang jarak latar belakang (persentil {PERSENTIL_OOD}): {amb_t:.2f}")
    print(f"Alarm palsu pada data uji | fitur daun: {(d_f_test > amb_f).mean() * 100:.1f}% | "
          f"latar: {(d_t_test > amb_t).mean() * 100:.1f}% | gabungan: "
          f"{((d_f_test > amb_f) | (d_t_test > amb_t)).mean() * 100:.1f}%")

    bundle["ood"] = {
        "Z_ref": Zf_train, "k": K_OOD, "ambang": amb_f,
        "tepi": {"scaler": scaler_t, "Z_ref": Zt_train, "k": K_OOD, "ambang": amb_t, "band": BAND},
    }
    joblib.dump(bundle, MODEL_PATH)
    print("Tersimpan:", MODEL_PATH, "(memuat pemeriksaan fitur daun + latar belakang)")


if __name__ == "__main__":
    main()