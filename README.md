# Deteksi Penyakit Daun Tomat dengan Ekstraksi Fitur Warna dan Tekstur serta Klasifikasi SVM

Proyek mata kuliah **Pengolahan Citra Digital (PCD)**, Teknik Informatika, Politeknik Negeri Lhokseumawe.

Aplikasi ini mengenali penyakit pada daun tomat dari sebuah foto. Citra daun diubah menjadi vektor fitur warna dan tekstur, lalu diklasifikasikan oleh model Support Vector Machine (SVM). Aplikasi dibuat dengan Streamlit dan juga memberi peringatan ketika foto yang diunggah berada di luar jangkauan model.

## Kelas yang Dikenali

Model mengenali 10 kelas daun tomat:

1. Bacterial spot
2. Early blight
3. Late blight
4. Leaf mold
5. Septoria leaf spot
6. Spider mites
7. Target spot
8. Tomato mosaic virus
9. Tomato yellow leaf curl virus
10. Healthy (daun sehat)

## Dataset

Dataset yang dipakai adalah **PlantVillage (kelas tomat)** dari Kaggle. Dataset **tidak disertakan** di repositori ini karena ukurannya besar.

1. Unduh dataset dari: `[https://www.kaggle.com/datasets/adilmubashirchaudhry/plant-village-dataset?resource=download&select=PlantVillageDataset]`
2. Ekstrak sehingga susunan foldernya menjadi:

```
Dataset/
└── PlantVillage/
    ├── Tomato_Bacterial_spot/
    ├── Tomato_Early_blight/
    ├── Tomato_healthy/
    └── ... (folder kelas lainnya)
```

Setelah gambar duplikat dibersihkan, data yang dipakai berjumlah 4873 gambar unik: 500 gambar per kelas, kecuali kelas mosaic virus yang berjumlah 373. Pembagian data latih dan uji adalah 3898 dan 975 gambar.

## Metode

1. **Segmentasi daun.** Latar belakang dipisahkan dari daun dengan GrabCut agar fitur hanya dihitung dari area daun.
2. **Ekstraksi fitur (48 fitur):**
   - Warna: rata-rata, standar deviasi, dan skewness pada ruang warna HSV, ditambah histogram kanal H dan S.
   - Tekstur: GLCM (Gray Level Co-occurrence Matrix) dan LBP (Local Binary Pattern).
3. **Klasifikasi.** SVM dengan kernel RBF. Hiperparameter dicari dengan GridSearchCV.
4. **Deteksi foto di luar jangkauan.** Sebuah foto ditolak apabila jarak fitur daunnya melebihi ambang batas atau apabila pemeriksaan latar belakangnya gagal. Ambang batas ditentukan dari data latih dan data uji.

## Hasil Evaluasi

Hasil pada 975 data uji untuk model final (GrabCut):

- Akurasi: sekitar 91,1%
- F1 macro: sekitar 0,913
- Hiperparameter terbaik: `C=10`, `gamma=scale`, `kernel=rbf`

Deteksi foto di luar jangkauan pada data uji menghasilkan alarm palsu sebesar 1,3% untuk pemeriksaan fitur daun, 1,5% untuk pemeriksaan latar belakang, dan 2,9% secara gabungan.

> Catatan: pada tahap pengembangan ditemukan gambar yang terbaca dua kali sehingga angka akurasi awal terlalu tinggi. Seluruh hasil di atas dihitung ulang setelah daftar file dibersihkan dari duplikat.

## Struktur Repositori

```
.
├── app.py                      # aplikasi Streamlit
├── Tambah_ood.py               # menambahkan deteksi foto di luar jangkauan ke model
├── PCD_tomat.ipynb             # notebook: ekstraksi fitur, pelatihan, dan evaluasi
├── svm_tomat_final.joblib      # model SVM final
├── fitur_grabcut.npz           # cache fitur hasil ekstraksi
├── requirements.txt            # daftar library
└── README.md
```

## Cara Menjalankan

1. Salin repositori:

   ```
   git clone https://github.com/fathan-mubina/pcd-deteksi-penyakit-daun-tomat.git
   cd pcd-deteksi-penyakit-daun-tomat
   ```

2. (Disarankan) buat lingkungan virtual:

   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

   Di Linux atau macOS, aktifkan dengan `source .venv/bin/activate`.

3. Pasang library:

   ```
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi:

   ```
   streamlit run App.py
   ```

5. Buka alamat yang tampil di terminal (biasanya `http://localhost:8501`), unggah foto daun tomat, dan lihat hasil prediksinya.

Untuk melatih ulang model, siapkan dataset seperti dijelaskan di atas, jalankan `PCD_tomat.ipynb` dari awal sampai akhir, lalu jalankan `python Tambah_ood.py` untuk menambahkan deteksi foto di luar jangkauan.

## Keterbatasan

- Model dilatih pada foto PlantVillage yang berlatar seragam, jadi foto lapangan dengan latar ramai atau pencahayaan berbeda dapat memberi hasil yang kurang andal.
- Foto yang terdeteksi berada di luar jangkauan model akan diberi peringatan dan tidak diprediksi.
- Model hanya mengenali 10 kelas di atas.

## Penulis

Fathan Mubina, Teknik Informatika, Politeknik Negeri Lhokseumawe.