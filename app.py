import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

MODEL_PATH = "svm_tomat_final.joblib"
LBP_P, LBP_R = 8, 1

NAMA_TAMPIL = {
    "Tomato_Bacterial_spot": "Bercak Bakteri (Bacterial Spot)",
    "Tomato_Early_blight": "Hawar Daun Awal (Early Blight)",
    "Tomato_Late_blight": "Hawar Daun Lanjut (Late Blight)",
    "Tomato_Leaf_Mold": "Jamur Daun (Leaf Mold)",
    "Tomato_Septoria_leaf_spot": "Bercak Daun Septoria (Septoria Leaf Spot)",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tungau Laba-laba (Spider Mites)",
    "Tomato__Target_Spot": "Bercak Target (Target Spot)",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Virus Keriting Daun Kuning (Yellow Leaf Curl Virus)",
    "Tomato__Tomato_mosaic_virus": "Virus Mosaik (Mosaic Virus)",
    "Tomato_healthy": "Daun Sehat (Healthy)",
}


def nama_tampil(kelas):
    return NAMA_TAMPIL.get(kelas, kelas.replace("_", " ").strip())


# ---------- Ekstraksi fitur (HARUS sama persis dengan yang dipakai saat pelatihan) ----------
def buat_mask_otsu_s(img_bgr):
    """Segmentasi sederhana: Otsu pada kanal Saturation + morfologi (kurang andal untuk latar berwarna)."""
    s = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if (mask > 0).mean() < 0.05:
        return np.ones(mask.shape, dtype=bool)
    return mask > 0


def buat_mask_grabcut(img_bgr, iterasi=4):
    """Segmentasi GrabCut dengan kotak awal 92% gambar; ambil komponen terbesar."""
    h, w = img_bgr.shape[:2]
    gc_mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.04), int(h * 0.04), int(w * 0.92), int(h * 0.92))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)                                   # hasil konsisten antar-jalan
    cv2.grabCut(img_bgr, gc_mask, rect, bgd, fgd, iterasi, cv2.GC_INIT_WITH_RECT)
    mask = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    n, label, stat, _ = cv2.connectedComponentsWithStats(mask)
    if n > 1:
        terbesar = 1 + np.argmax(stat[1:, cv2.CC_STAT_AREA])
        mask = (label == terbesar).astype(np.uint8) * 255
    luas = (mask > 0).mean()
    if luas < 0.05 or luas > 0.97:                      # gagal -> pakai seluruh gambar
        return np.ones((h, w), dtype=bool)
    return mask > 0


def buat_mask(img_bgr, metode="grabcut"):
    if metode == "none":
        return np.ones(img_bgr.shape[:2], dtype=bool)
    if metode == "otsu_s":
        return buat_mask_otsu_s(img_bgr)
    return buat_mask_grabcut(img_bgr)


def fitur_warna_v2(img_bgr, mask):
    px = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)[mask].astype(np.float32)
    fitur = []
    for c in range(3):
        ch = px[:, c]
        fitur += [ch.mean(), ch.std(), skew(ch)]
    n = len(px)
    fitur += list(np.histogram(px[:, 0], bins=16, range=(0, 180))[0] / n)
    fitur += list(np.histogram(px[:, 1], bins=8, range=(0, 256))[0] / n)
    return fitur


def fitur_tekstur(img_bgr, levels=32):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = (gray // (256 // levels)).astype(np.uint8)
    glcm = graycomatrix(gray, distances=[1],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=levels, symmetric=True, normed=True)
    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    return [graycoprops(glcm, p).mean() for p in props]


def fitur_lbp(img_bgr, mask):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    hist, _ = np.histogram(lbp[mask], bins=LBP_P + 2, range=(0, LBP_P + 2))
    return list(hist / max(hist.sum(), 1))


def metode_dari_bundle(bundle):
    """Kompatibel dengan model lama (kunci 'segmentasi') dan model baru (kunci 'metode_mask')."""
    if "metode_mask" in bundle:
        return bundle["metode_mask"]
    return "otsu_s" if bundle.get("segmentasi", True) else "none"


def praproses(img_bgr, img_size, metode):
    """Resize + blur, lalu buat mask. Mengembalikan (gambar_proses, mask)."""
    img = cv2.resize(img_bgr, tuple(img_size))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, buat_mask(img, metode)


def ekstrak_fitur_array(img, mask):
    v = fitur_warna_v2(img, mask) + fitur_tekstur(img) + fitur_lbp(img, mask)
    return np.nan_to_num(np.array(v, dtype=np.float32))


# ---------- Model ----------
@st.cache_resource
def muat_model():
    return joblib.load(MODEL_PATH)


def prediksi(img_bgr, bundle):
    model = bundle["model"]
    classes = bundle["classes"]
    metode = metode_dari_bundle(bundle)
    ukuran = tuple(bundle.get("img_size", (256, 256)))
    img, mask = praproses(img_bgr, ukuran, metode)
    x = ekstrak_fitur_array(img, mask).reshape(1, -1)
    idx = int(model.predict(x)[0])
    proba = None
    if hasattr(model, "predict_proba"):          # hanya ada jika SVC dilatih dengan probability=True
        proba = model.predict_proba(x)[0]
    return {"img": img, "mask": mask, "idx": idx, "kelas": classes[idx], "proba": proba,
            "ood": cek_ood(model, x, bundle.get("ood"), cv2.resize(img_bgr, ukuran), mask, metode)}


def fitur_tepi_lab(img_bgr, b=10):
    """Median dan std kanal Lab pada bingkai pinggir gambar -> 6 fitur (sama dengan tambah_ood.py)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    px = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                         lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    return np.concatenate([np.median(px, axis=0), px.std(axis=0)])


def _jarak_ke_tetangga(Z_ref, z, k):
    return float(np.sort(np.linalg.norm(Z_ref - z, axis=1))[k - 1])


def cek_ood(model, x, cfg, img_asli, mask, metode):
    """Pemeriksaan 'foto di luar jangkauan'. None jika model tidak membawa data acuan OOD.
    Tiga alasan yang mungkin: fitur daun jauh, latar berbeda, atau daun tidak terpisah dari latar."""
    if cfg is None:
        return None
    alasan = []
    d = _jarak_ke_tetangga(cfg["Z_ref"], model[0].transform(x).astype(np.float32), cfg["k"])
    amb = float(cfg["ambang"])
    if d > amb:
        alasan.append(f"Fitur warna dan tekstur daun berbeda dari data latih (jarak {d:.2f} > ambang {amb:.2f}).")

    d_t = amb_t = None
    tepi = cfg.get("tepi")
    if tepi is not None:
        zt = tepi["scaler"].transform(fitur_tepi_lab(img_asli, tepi.get("band", 10)).reshape(1, -1)).astype(np.float32)
        d_t = _jarak_ke_tetangga(tepi["Z_ref"], zt, tepi["k"])
        amb_t = float(tepi["ambang"])
        if d_t > amb_t:
            alasan.append(f"Latar belakang foto berbeda dari foto latih (jarak {d_t:.2f} > ambang {amb_t:.2f}).")

    if metode != "none" and bool(mask.all()):
        alasan.append("Daun tidak terpisah dari latar (segmentasi tidak menemukan batas daun).")

    return {"jarak": d, "ambang": amb, "jarak_tepi": d_t, "ambang_tepi": amb_t,
            "alasan": alasan, "di_luar": len(alasan) > 0}


# ---------- Tampilan ----------
def main():
    st.set_page_config(page_title="Deteksi Penyakit Daun Tomat", page_icon="🍅", layout="wide")
    st.title("🍅 Deteksi Penyakit Daun Tomat")
    st.caption("Ekstraksi fitur warna dan tekstur + klasifikasi Support Vector Machine (SVM)")

    try:
        bundle = muat_model()
    except FileNotFoundError:
        st.error(f"File model '{MODEL_PATH}' tidak ditemukan. "
                 "Letakkan di folder yang sama dengan app.py.")
        st.stop()

    with st.sidebar:
        st.header("Tentang Model")
        st.write(f"Jumlah kelas: **{len(bundle['classes'])}**")
        st.write(f"Jumlah fitur: **{len(bundle.get('feature_names', []))}**")
        st.write(f"Segmentasi daun: **{metode_dari_bundle(bundle)}**")
        st.markdown("**Fitur yang dipakai**\n"
                    "1. Warna HSV: mean, std, skewness, histogram\n"
                    "2. Tekstur: GLCM\n"
                    "3. Tekstur: LBP")
        st.write("Deteksi foto di luar jangkauan: **" + ("aktif" if bundle.get("ood") else "tidak tersedia") + "**")
        st.markdown("**Kelas**")
        for k in bundle["classes"]:
            st.write("- " + nama_tampil(k))

    file = st.file_uploader("Unggah foto daun tomat (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if file is None:
        st.info("Unggah satu foto daun tomat untuk mulai. Hasil terbaik: satu daun, "
                "latar polos, pencahayaan cukup.")
        return

    img_bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        st.error("File tidak bisa dibaca sebagai gambar.")
        return

    with st.spinner("Mengekstraksi fitur dan memprediksi..."):
        hasil = prediksi(img_bgr, bundle)

    kolom = st.columns(3)
    kolom[0].image(cv2.cvtColor(hasil["img"], cv2.COLOR_BGR2RGB), caption="Gambar (setelah resize + blur)")
    kolom[1].image(hasil["mask"].astype(np.uint8) * 255, caption="Mask segmentasi")
    segmen = cv2.bitwise_and(hasil["img"], hasil["img"], mask=hasil["mask"].astype(np.uint8) * 255)
    kolom[2].image(cv2.cvtColor(segmen, cv2.COLOR_BGR2RGB), caption="Area daun")

    st.divider()
    st.subheader("Hasil Prediksi")
    ood = hasil["ood"]
    if ood is not None and ood["di_luar"]:
        daftar = "\n".join(f"- {a}" for a in ood["alasan"])
        st.error("⚠️ **Foto ini di luar jangkauan model.** Foto berbeda dari data latih "
                 "(foto PlantVillage: satu daun, latar polos). Prediksi di bawah **tidak dapat diandalkan**, "
                 "meskipun tingkat keyakinannya terlihat tinggi.\n\n" + daftar)
    sehat = "healthy" in hasil["kelas"].lower()
    teks = nama_tampil(hasil["kelas"])
    (st.success if sehat else st.warning)(f"**{teks}**" + (" (tidak andal)" if ood and ood["di_luar"] else ""))

    if ood is not None:
        teks_jarak = f"Jarak fitur daun: {ood['jarak']:.2f} (ambang {ood['ambang']:.2f})"
        if ood["jarak_tepi"] is not None:
            teks_jarak += f" | jarak latar: {ood['jarak_tepi']:.2f} (ambang {ood['ambang_tepi']:.2f})"
        st.caption(teks_jarak + " - " + ("di luar jangkauan." if ood["di_luar"] else "sesuai dengan sebaran data latih."))

    if hasil["proba"] is not None:
        st.metric("Tingkat keyakinan", f"{hasil['proba'][hasil['idx']] * 100:.1f}%")
        seri = pd.Series(hasil["proba"] * 100, index=[nama_tampil(k) for k in bundle["classes"]])
        st.write("Probabilitas per kelas (%)")
        st.bar_chart(seri.sort_values(ascending=False).head(5))
    else:
        st.caption("Model ini dilatih tanpa probability=True, sehingga tingkat keyakinan tidak ditampilkan.")

    st.caption("Prototipe untuk keperluan akademik; bukan pengganti diagnosis ahli pertanian.")


if __name__ == "__main__":
    main()