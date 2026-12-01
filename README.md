# SPK CoCoSo - Perangkingan Laptop (Streamlit App)

Aplikasi ini menjalankan seluruh perhitungan metode **CoCoSo (Combined Compromise
Solution)** untuk merangking laptop terbaik, sesuai Laporan SPK oleh A'an Abdul Nidhom
(E41240241).

## Cara Menjalankan di Komputer Lokal

1. **Pastikan Python sudah terinstal** (disarankan Python 3.9 ke atas).
   Cek dengan:
   ```bash
   python --version
   ```

2. **Buka folder ini di terminal / Command Prompt**, lalu install library yang
   dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi:**
   ```bash
   streamlit run app.py
   ```

4. Browser akan terbuka otomatis ke alamat seperti:
   `http://localhost:8501`

   Jika tidak terbuka otomatis, salin alamat tersebut dan buka manual di browser.

5. Untuk menghentikan aplikasi, kembali ke terminal dan tekan `Ctrl + C`.

## Fitur Aplikasi

- **Tab 1 — Data & Kriteria**: edit data alternatif laptop (tambah/hapus baris),
  atur bobot dan tipe (Benefit/Cost) tiap kriteria.
- **Tab 2 — Proses Perhitungan**: lihat tahapan lengkap — matriks keputusan,
  normalisasi, S_i (SAW), P_i (WEP), serta k_a, k_b, k_c.
- **Tab 3 — Hasil & Perangkingan**: tabel rangking akhir, grafik batang skor K_i,
  rekomendasi laptop terbaik, dan tombol unduh hasil ke CSV.
- **Tab 4 — Tentang Metode**: penjelasan singkat metode CoCoSo dan referensi.

Data default sudah diisi sesuai 8 alternatif laptop (A1–A8) dan bobot kriteria
(C1–C5) dari laporan, tetapi semuanya bisa diubah langsung lewat antarmuka.

