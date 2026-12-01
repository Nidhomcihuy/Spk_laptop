import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="SPK CoCoSo - Perangkingan Laptop", layout="wide")

# ----------------------------------------------------------------------------
# DATA DEFAULT (sesuai Laporan SPK CoCoSo - A'an Abdul Nidhom E41240241)
# ----------------------------------------------------------------------------
DEFAULT_DATA = pd.DataFrame({
    "Kode": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
    "Nama Laptop": [
        "Lenovo IdeaPad 320", "Asus VivoBook 15", "Dell Inspiron 15",
        "HP Pavilion 15", "Acer Aspire 5", "Lenovo ThinkPad E480",
        "Dell XPS 13", "Asus ZenBook UX430",
    ],
    "C1_RAM_GB": [8, 8, 8, 16, 8, 16, 16, 16],
    "C2_SSD_GB": [256, 512, 512, 1000, 512, 512, 512, 512],
    "C3_CPU_GHz": [2.5, 1.6, 1.6, 1.8, 1.6, 1.8, 1.8, 1.8],
    "C4_Layar_in": [15.6, 15.6, 15.6, 15.6, 15.6, 14.0, 13.3, 14.0],
    "C5_Harga_EUR": [499, 649, 599, 849, 579, 999, 1149, 1099],
})

CRITERIA = ["C1_RAM_GB", "C2_SSD_GB", "C3_CPU_GHz", "C4_Layar_in", "C5_Harga_EUR"]
CRITERIA_LABELS = {
    "C1_RAM_GB": "C1: RAM (GB)",
    "C2_SSD_GB": "C2: SSD (GB)",
    "C3_CPU_GHz": "C3: CPU (GHz)",
    "C4_Layar_in": "C4: Layar (in)",
    "C5_Harga_EUR": "C5: Harga (€)",
}
DEFAULT_WEIGHTS = {"C1_RAM_GB": 0.25, "C2_SSD_GB": 0.20, "C3_CPU_GHz": 0.20,
                   "C4_Layar_in": 0.10, "C5_Harga_EUR": 0.25}
DEFAULT_TYPES = {"C1_RAM_GB": "Benefit", "C2_SSD_GB": "Benefit", "C3_CPU_GHz": "Benefit",
                 "C4_Layar_in": "Benefit", "C5_Harga_EUR": "Cost"}

# ----------------------------------------------------------------------------
# FUNGSI PERHITUNGAN COCOSO
# ----------------------------------------------------------------------------
def normalisasi(df, criteria, types):
    r = pd.DataFrame(index=df.index, columns=criteria, dtype=float)
    for c in criteria:
        x = df[c].astype(float)
        xmin, xmax = x.min(), x.max()
        rng = xmax - xmin
        if rng == 0:
            r[c] = 1.0
        elif types[c] == "Benefit":
            r[c] = (x - xmin) / rng
        else:  # Cost
            r[c] = (xmax - x) / rng
    return r

def hitung_cocoso(r, weights, criteria, lam=0.5):
    w = np.array([weights[c] for c in criteria])

    S = (r[criteria].values * w).sum(axis=1)               # SAW
    # WEP: r_ij ^ w_j  (hindari 0^w = 0 memang valid, 0**0 akan error -> aman krn w>0)
    P = np.power(r[criteria].values, w).sum(axis=1)         # WEP

    sum_SP = (P + S).sum()
    k_a = (P + S) / sum_SP
    k_b = (S / S.min()) + (P / P.min())
    k_c = (lam * S + (1 - lam) * P) / (lam * S.max() + (1 - lam) * P.max())

    K = (k_a * k_b * k_c) ** (1 / 3) + (1 / 3) * (k_a + k_b + k_c)

    hasil = pd.DataFrame({
        "S_i (SAW)": S, "P_i (WEP)": P,
        "k_a": k_a, "k_b": k_b, "k_c": k_c,
        "K_i (Skor Akhir)": K,
    }, index=r.index)
    hasil["Rangking"] = hasil["K_i (Skor Akhir)"].rank(ascending=False).astype(int)
    return hasil.sort_values("Rangking")

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("💻 SPK Perangkingan Laptop Terbaik — Metode CoCoSo")
st.caption("Combined Compromise Solution (Yazdani et al., 2019) · Dataset: Kaggle Laptop Prices")

tab1, tab2, tab3, tab4 = st.tabs(
    ["1️⃣ Data & Kriteria", "2️⃣ Proses Perhitungan", "3️⃣ Hasil & Perangkingan", "ℹ️ Tentang Metode"]
)

# --- TAB 1: INPUT DATA & KRITERIA -------------------------------------------
with tab1:
    st.subheader("Data Alternatif Laptop")
    st.write("Anda bisa mengedit tabel di bawah ini, menambah/menghapus baris, atau mengganti nilainya.")

    if "data" not in st.session_state:
        st.session_state.data = DEFAULT_DATA.copy()

    edited_df = st.data_editor(
        st.session_state.data,
        num_rows="dynamic",
        use_container_width=True,
        key="editor_data",
    )
    st.session_state.data = edited_df

    st.subheader("Bobot & Tipe Kriteria")
    st.write("Pastikan total bobot = 1.00")

    cols = st.columns(len(CRITERIA))
    weights = {}
    types = {}
    for i, c in enumerate(CRITERIA):
        with cols[i]:
            st.markdown(f"**{CRITERIA_LABELS[c]}**")
            weights[c] = st.number_input(
                "Bobot", min_value=0.0, max_value=1.0,
                value=DEFAULT_WEIGHTS[c], step=0.05, key=f"w_{c}",
            )
            types[c] = st.selectbox(
                "Tipe", ["Benefit", "Cost"],
                index=0 if DEFAULT_TYPES[c] == "Benefit" else 1,
                key=f"t_{c}",
            )

    total_bobot = sum(weights.values())
    if abs(total_bobot - 1.0) > 1e-6:
        st.warning(f"⚠️ Total bobot saat ini = {total_bobot:.2f}. Idealnya total bobot = 1.00")
    else:
        st.success(f"✅ Total bobot = {total_bobot:.2f}")

    lam = st.slider("Nilai λ (lambda) untuk skor k_c", 0.0, 1.0, 0.5, 0.05)

    st.session_state.weights = weights
    st.session_state.types = types
    st.session_state.lam = lam

# --- VALIDASI DATA -----------------------------------------------------------
df = st.session_state.data.dropna(subset=["Nama Laptop"]).reset_index(drop=True)
valid = len(df) >= 2 and all(c in df.columns for c in CRITERIA)

if not valid:
    st.error("Data belum lengkap. Pastikan ada minimal 2 alternatif dan semua kolom kriteria terisi.")
    st.stop()

df.index = df["Kode"] if "Kode" in df.columns else df.index

weights = st.session_state.get("weights", DEFAULT_WEIGHTS)
types = st.session_state.get("types", DEFAULT_TYPES)
lam = st.session_state.get("lam", 0.5)

r = normalisasi(df, CRITERIA, types)
hasil = hitung_cocoso(r, weights, CRITERIA, lam)

# --- TAB 2: PROSES PERHITUNGAN ------------------------------------------------
with tab2:
    st.subheader("Langkah 1: Matriks Keputusan Awal")
    st.dataframe(df[["Nama Laptop"] + CRITERIA].rename(columns=CRITERIA_LABELS), use_container_width=True)

    st.subheader("Langkah 2: Matriks Ternormalisasi (r_ij)")
    r_display = r.copy()
    r_display.insert(0, "Nama Laptop", df["Nama Laptop"].values)
    st.dataframe(r_display.rename(columns=CRITERIA_LABELS).style.format(
        {CRITERIA_LABELS[c]: "{:.3f}" for c in CRITERIA}), use_container_width=True)

    st.subheader("Langkah 3: Skor S_i (SAW) dan P_i (WEP)")
    sp_display = hasil[["S_i (SAW)", "P_i (WEP)"]].copy()
    sp_display.insert(0, "Nama Laptop", df.loc[sp_display.index, "Nama Laptop"].values)
    st.dataframe(sp_display.style.format({"S_i (SAW)": "{:.4f}", "P_i (WEP)": "{:.4f}"}),
                 use_container_width=True)

    st.subheader("Langkah 4: Tiga Skor Agregasi (k_a, k_b, k_c)")
    ka_display = hasil[["k_a", "k_b", "k_c"]].copy()
    ka_display.insert(0, "Nama Laptop", df.loc[ka_display.index, "Nama Laptop"].values)
    st.dataframe(ka_display.style.format({"k_a": "{:.4f}", "k_b": "{:.4f}", "k_c": "{:.4f}"}),
                 use_container_width=True)

    st.subheader("Langkah 5: Skor Akhir K_i")
    st.latex(r"K_i = (k_a \times k_b \times k_c)^{1/3} + \frac{1}{3}(k_a + k_b + k_c)")

# --- TAB 3: HASIL & PERANGKINGAN ----------------------------------------------
with tab3:
    st.subheader("🏆 Hasil Perangkingan Akhir")

    final_table = hasil.copy()
    final_table.insert(0, "Nama Laptop", df.loc[final_table.index, "Nama Laptop"].values)
    for c in CRITERIA:
        final_table[CRITERIA_LABELS[c]] = df.loc[final_table.index, c].values
    final_table = final_table[
        ["Rangking", "Nama Laptop"] + [CRITERIA_LABELS[c] for c in CRITERIA] + ["K_i (Skor Akhir)"]
    ]

    st.dataframe(
        final_table.style.format({"K_i (Skor Akhir)": "{:.4f}"}),
        use_container_width=True, hide_index=True,
    )

    best_code = hasil.index[0]
    best_row = df.loc[best_code]
    st.success(
        f"### 🥇 Rekomendasi Terbaik: **{best_row['Nama Laptop']}**\n"
        f"- Skor K_i: **{hasil.loc[best_code, 'K_i (Skor Akhir)']:.4f}**\n"
        f"- RAM: {best_row['C1_RAM_GB']} GB · SSD: {best_row['C2_SSD_GB']} GB · "
        f"CPU: {best_row['C3_CPU_GHz']} GHz · Layar: {best_row['C4_Layar_in']}\" · "
        f"Harga: €{best_row['C5_Harga_EUR']}"
    )

    st.subheader("📊 Grafik Perbandingan Skor K_i")
    chart_df = final_table.set_index("Nama Laptop")["K_i (Skor Akhir)"].sort_values()
    st.bar_chart(chart_df)

    csv = final_table.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Unduh Hasil (CSV)", csv, "hasil_perangkingan_cocoso.csv", "text/csv")

# --- TAB 4: TENTANG METODE ----------------------------------------------------
with tab4:
    st.subheader("Tentang Metode CoCoSo")
    st.markdown("""
**CoCoSo (Combined Compromise Solution)** dikembangkan oleh Yazdani, Zarate, Zavadskas,
dan Turskis (2019). Metode ini menggabungkan pendekatan **Simple Additive Weighting (SAW)**
dan **Weighted Exponential Product (WEP)** menjadi satu skor kompromi akhir.

**Keunggulan:**
1. Menggabungkan pendekatan *additive* dan *multiplicative* dalam satu framework.
2. Menghasilkan tiga skor agregasi (k_a, k_b, k_c) yang saling melengkapi.
3. Lebih stabil terhadap perubahan bobot kriteria dibanding TOPSIS/SAW/WP konvensional.
4. Mampu menangani dataset berskala besar secara efisien.

**Referensi:**
Yazdani, M., Zarate, P., Zavadskas, E.K., & Turskis, Z. (2019). *A Combined Compromise
Solution (CoCoSo) method for multi-criteria decision-making problems.* Management
Decision, 57(9), 2501-2519.
""")

st.markdown("---")
st.caption("Dibuat berdasarkan Laporan SPK CoCoSo — A'an Abdul Nidhom (E41240241), Politeknik Negeri Jember, 2026")