import re
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="SPK CoCoSo - Perangkingan Laptop", layout="wide")

CRITERIA = ["C1_RAM_GB", "C2_SSD_GB", "C3_CPU_GHz", "C4_Layar_in", "C5_Harga"]
CRITERIA_LABELS = {
    "C1_RAM_GB": "C1: RAM (GB)",
    "C2_SSD_GB": "C2: SSD (GB)",
    "C3_CPU_GHz": "C3: CPU (GHz)",
    "C4_Layar_in": "C4: Layar (in)",
    "C5_Harga": "C5: Harga",
}
DEFAULT_WEIGHTS = {"C1_RAM_GB": 0.25, "C2_SSD_GB": 0.20, "C3_CPU_GHz": 0.20,
                   "C4_Layar_in": 0.10, "C5_Harga": 0.25}
DEFAULT_TYPES = {"C1_RAM_GB": "Benefit", "C2_SSD_GB": "Benefit", "C3_CPU_GHz": "Benefit",
                 "C4_Layar_in": "Benefit", "C5_Harga": "Cost"}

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
    "C5_Harga": [499, 649, 599, 849, 579, 999, 1149, 1099],
})

# Katalog contoh konfigurasi laptop nyata di pasaran (perkiraan, untuk mempercepat input).
# Harga dalam Rupiah dan merupakan CONTOH/PERKIRAAN -- selalu bisa diedit sebelum ditambahkan.
CATALOG = [
    {"Brand": "Lenovo", "Model": "IdeaPad Slim 3",      "RAM": 8,  "SSD": 512,  "CPU": 1.7, "Layar": 14.0, "Harga": 6_500_000},
    {"Brand": "Lenovo", "Model": "ThinkPad E14 Gen 5",  "RAM": 16, "SSD": 512,  "CPU": 2.1, "Layar": 14.0, "Harga": 12_500_000},
    {"Brand": "Asus",   "Model": "Vivobook 15",         "RAM": 8,  "SSD": 512,  "CPU": 1.6, "Layar": 15.6, "Harga": 7_200_000},
    {"Brand": "Asus",   "Model": "Zenbook 14 OLED",     "RAM": 16, "SSD": 1000, "CPU": 2.2, "Layar": 14.0, "Harga": 15_900_000},
    {"Brand": "Dell",   "Model": "Inspiron 15",         "RAM": 8,  "SSD": 512,  "CPU": 1.7, "Layar": 15.6, "Harga": 8_300_000},
    {"Brand": "Dell",   "Model": "XPS 13",              "RAM": 16, "SSD": 512,  "CPU": 2.4, "Layar": 13.4, "Harga": 21_000_000},
    {"Brand": "HP",     "Model": "Pavilion 14",         "RAM": 8,  "SSD": 512,  "CPU": 1.6, "Layar": 14.0, "Harga": 8_900_000},
    {"Brand": "HP",     "Model": "Pavilion 15",         "RAM": 16, "SSD": 1000, "CPU": 1.8, "Layar": 15.6, "Harga": 13_500_000},
    {"Brand": "Acer",   "Model": "Aspire 5",            "RAM": 8,  "SSD": 512,  "CPU": 1.6, "Layar": 15.6, "Harga": 7_800_000},
    {"Brand": "Acer",   "Model": "Swift Go 14",         "RAM": 16, "SSD": 512,  "CPU": 2.3, "Layar": 14.0, "Harga": 11_500_000},
    {"Brand": "Apple",  "Model": "MacBook Air M2",      "RAM": 8,  "SSD": 256,  "CPU": 3.5, "Layar": 13.6, "Harga": 16_500_000},
    {"Brand": "MSI",    "Model": "Modern 14",           "RAM": 16, "SSD": 512,  "CPU": 2.1, "Layar": 14.0, "Harga": 10_900_000},
]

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
    w_sum = w.sum()
    if w_sum == 0:
        w_sum = 1.0
    w = w / w_sum  # normalisasi bobot agar total = 1 meski user mengisi sembarang angka

    S = (r[criteria].values * w).sum(axis=1)               # SAW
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


def generate_next_code(df):
    nums = []
    if "Kode" in df.columns:
        for k in df["Kode"].astype(str):
            m = re.match(r"A(\d+)", k.strip())
            if m:
                nums.append(int(m.group(1)))
    next_n = (max(nums) + 1) if nums else 1
    return f"A{next_n}"


# ----------------------------------------------------------------------------
# STATE AWAL
# ----------------------------------------------------------------------------
if "data" not in st.session_state:
    st.session_state.data = DEFAULT_DATA.copy()
if "currency" not in st.session_state:
    st.session_state.currency = "Rp"

# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("💻 SPK Perangkingan Laptop Terbaik — Metode CoCoSo")
st.caption("Combined Compromise Solution (Yazdani et al., 2019) · Tambahkan laptop & konfigurasi Anda sendiri untuk dibandingkan")

tab_add, tab_data, tab_proses, tab_hasil, tab_info = st.tabs(
    ["➕ Tambah Laptop", "📋 Daftar & Kriteria", "🧮 Proses Perhitungan", "🏆 Hasil & Perangkingan", "ℹ️ Tentang Metode"]
)

# --- TAB TAMBAH LAPTOP --------------------------------------------------------
with tab_add:
    st.subheader("Tambah Laptop ke Daftar Perbandingan")

    mode = st.radio(
        "Sumber data laptop",
        ["📚 Pilih dari katalog contoh", "✍️ Input manual / konfigurasi custom"],
        horizontal=True,
    )

    if mode.startswith("📚"):
        st.caption("Spesifikasi berikut adalah **contoh/perkiraan** untuk mempercepat input — "
                   "silakan sesuaikan RAM, SSD, CPU, layar, dan harga sesuai konfigurasi & harga aktual yang ingin dibandingkan.")
        brands = sorted({item["Brand"] for item in CATALOG})
        c_brand, c_model = st.columns(2)
        with c_brand:
            brand = st.selectbox("Merek", brands)
        models = [item for item in CATALOG if item["Brand"] == brand]
        with c_model:
            model_name = st.selectbox("Model", [m["Model"] for m in models])
        preset = next(m for m in models if m["Model"] == model_name)
        default_name = f"{brand} {model_name}"
    else:
        preset = {"RAM": 8, "SSD": 512, "CPU": 1.6, "Layar": 14.0, "Harga": 5_000_000}
        default_name = ""

    with st.form("form_tambah", clear_on_submit=True):
        nama = st.text_input("Nama Laptop", value=default_name, placeholder="contoh: Lenovo LOQ 15")

        colA, colB, colC = st.columns(3)
        with colA:
            ram = st.number_input("RAM (GB)", min_value=2, max_value=128, value=int(preset["RAM"]), step=2)
            ssd = st.number_input("SSD / Storage (GB)", min_value=64, max_value=8000, value=int(preset["SSD"]), step=64)
        with colB:
            cpu = st.number_input("Kecepatan CPU (GHz)", min_value=0.5, max_value=6.0, value=float(preset["CPU"]), step=0.1, format="%.1f")
            layar = st.number_input("Ukuran Layar (inci)", min_value=10.0, max_value=18.0, value=float(preset["Layar"]), step=0.1, format="%.1f")
        with colC:
            currency = st.text_input("Simbol mata uang", value=st.session_state.currency)
            harga = st.number_input(f"Harga ({currency})", min_value=0, value=int(preset["Harga"]), step=50_000)

        submitted = st.form_submit_button("➕ Tambah ke Daftar Perbandingan", use_container_width=True)

        if submitted:
            if not nama.strip():
                st.error("Nama laptop tidak boleh kosong.")
            else:
                st.session_state.currency = currency.strip() or "Rp"
                kode_baru = generate_next_code(st.session_state.data)
                new_row = pd.DataFrame([{
                    "Kode": kode_baru, "Nama Laptop": nama.strip(),
                    "C1_RAM_GB": ram, "C2_SSD_GB": ssd, "C3_CPU_GHz": cpu,
                    "C4_Layar_in": layar, "C5_Harga": harga,
                }])
                st.session_state.data = pd.concat([st.session_state.data, new_row], ignore_index=True)
                st.success(f"✅ **{nama}** ditambahkan ke daftar perbandingan!")

    st.markdown("---")
    col_reset, col_clear = st.columns(2)
    with col_reset:
        if st.button("↩️ Reset ke 8 Laptop Contoh (Laporan)", use_container_width=True):
            st.session_state.data = DEFAULT_DATA.copy()
            st.rerun()
    with col_clear:
        if st.button("🗑️ Kosongkan Seluruh Daftar", use_container_width=True):
            st.session_state.data = DEFAULT_DATA.iloc[0:0].copy()
            st.rerun()

    st.caption(f"Jumlah laptop saat ini dalam daftar: **{len(st.session_state.data)}**")

# --- TAB DAFTAR & KRITERIA -----------------------------------------------------
with tab_data:
    st.subheader("Daftar Laptop yang Dibandingkan")
    st.write("Anda juga bisa mengedit nilai langsung di tabel ini, atau menghapus baris (klik ikon 🗑️ di tabel).")

    currency = st.session_state.currency
    display_cols = {**CRITERIA_LABELS, "C5_Harga": f"C5: Harga ({currency})"}

    edited_df = st.data_editor(
        st.session_state.data.rename(columns=display_cols),
        num_rows="dynamic",
        use_container_width=True,
        key="editor_data",
    )
    # kembalikan nama kolom asli untuk dipakai internal
    inverse_cols = {v: k for k, v in display_cols.items()}
    st.session_state.data = edited_df.rename(columns=inverse_cols)

    st.subheader("Kriteria: Aktifkan, Bobot, dan Tipe")
    st.write("Centang kriteria yang ingin disertakan dalam perhitungan, lalu atur bobot dan tipenya (Benefit/Cost).")

    cols = st.columns(len(CRITERIA))
    active, weights, types = {}, {}, {}
    for i, c in enumerate(CRITERIA):
        label = display_cols[c]
        with cols[i]:
            st.markdown(f"**{label}**")
            active[c] = st.checkbox("Sertakan", value=True, key=f"act_{c}")
            weights[c] = st.number_input(
                "Bobot", min_value=0.0, max_value=1.0,
                value=DEFAULT_WEIGHTS[c], step=0.05, key=f"w_{c}",
                disabled=not active[c],
            )
            types[c] = st.selectbox(
                "Tipe", ["Benefit", "Cost"],
                index=0 if DEFAULT_TYPES[c] == "Benefit" else 1,
                key=f"t_{c}", disabled=not active[c],
            )

    selected_criteria = [c for c in CRITERIA if active[c]]

    if len(selected_criteria) < 2:
        st.error("⚠️ Pilih minimal 2 kriteria untuk dapat melakukan perhitungan CoCoSo.")
    else:
        total_bobot = sum(weights[c] for c in selected_criteria)
        if abs(total_bobot - 1.0) > 1e-6:
            st.info(f"ℹ️ Total bobot kriteria aktif = {total_bobot:.2f} (akan dinormalisasi otomatis menjadi 1.00 saat dihitung).")
        else:
            st.success(f"✅ Total bobot kriteria aktif = {total_bobot:.2f}")

    lam = st.slider("Nilai λ (lambda) untuk skor k_c", 0.0, 1.0, 0.5, 0.05)

    st.session_state.weights = weights
    st.session_state.types = types
    st.session_state.lam = lam
    st.session_state.selected_criteria = selected_criteria

# --- VALIDASI & PERHITUNGAN ----------------------------------------------------
df = st.session_state.data.dropna(subset=["Nama Laptop"]).reset_index(drop=True)
selected_criteria = st.session_state.get("selected_criteria", CRITERIA)
weights = st.session_state.get("weights", DEFAULT_WEIGHTS)
types = st.session_state.get("types", DEFAULT_TYPES)
lam = st.session_state.get("lam", 0.5)
currency = st.session_state.currency

valid = len(df) >= 2 and all(c in df.columns for c in selected_criteria) and len(selected_criteria) >= 2

if not valid:
    st.warning("⚠️ Tambahkan minimal 2 laptop (tab **Tambah Laptop**) dan pilih minimal 2 kriteria aktif (tab **Daftar & Kriteria**) untuk melihat hasil perhitungan.")
    st.stop()

df.index = df["Kode"] if "Kode" in df.columns else df.index

r = normalisasi(df, selected_criteria, types)
hasil = hitung_cocoso(r, weights, selected_criteria, lam)

active_labels = ", ".join(CRITERIA_LABELS[c] for c in selected_criteria)

# --- TAB PROSES PERHITUNGAN ----------------------------------------------------
with tab_proses:
    st.caption(f"Kriteria yang digunakan dalam perhitungan ini: **{active_labels}**")

    st.subheader("Langkah 1: Matriks Keputusan Awal")
    display_cols = {**CRITERIA_LABELS, "C5_Harga": f"C5: Harga ({currency})"}
    st.dataframe(df[["Nama Laptop"] + selected_criteria].rename(columns=display_cols), use_container_width=True)

    st.subheader("Langkah 2: Matriks Ternormalisasi (r_ij)")
    r_display = r.copy()
    r_display.insert(0, "Nama Laptop", df["Nama Laptop"].values)
    st.dataframe(r_display.rename(columns=display_cols).style.format(
        {display_cols[c]: "{:.3f}" for c in selected_criteria}), use_container_width=True)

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

# --- TAB HASIL & PERANGKINGAN ---------------------------------------------------
with tab_hasil:
    st.subheader("🏆 Hasil Perangkingan Akhir")
    st.caption(f"Berdasarkan kriteria: **{active_labels}**")

    display_cols = {**CRITERIA_LABELS, "C5_Harga": f"C5: Harga ({currency})"}
    final_table = hasil.copy()
    final_table.insert(0, "Nama Laptop", df.loc[final_table.index, "Nama Laptop"].values)
    for c in selected_criteria:
        final_table[display_cols[c]] = df.loc[final_table.index, c].values
    final_table = final_table[
        ["Rangking", "Nama Laptop"] + [display_cols[c] for c in selected_criteria] + ["K_i (Skor Akhir)"]
    ]

    st.dataframe(
        final_table.style.format({"K_i (Skor Akhir)": "{:.4f}"}),
        use_container_width=True, hide_index=True,
    )

    best_code = hasil.index[0]
    best_row = df.loc[best_code]
    spek_terpilih = " · ".join(f"{CRITERIA_LABELS[c].split(': ')[1]}: {best_row[c]}" for c in selected_criteria if c != "C5_Harga")
    harga_terpilih = f"Harga: {currency}{best_row['C5_Harga']:,.0f}".replace(",", ".") if "C5_Harga" in selected_criteria else ""
    st.success(
        f"### 🥇 Rekomendasi Terbaik: **{best_row['Nama Laptop']}**\n"
        f"- Skor K_i: **{hasil.loc[best_code, 'K_i (Skor Akhir)']:.4f}**\n"
        f"- {spek_terpilih}" + (f" · {harga_terpilih}" if harga_terpilih else "")
    )

    st.subheader("📊 Grafik Perbandingan Skor K_i")
    chart_df = final_table.set_index("Nama Laptop")["K_i (Skor Akhir)"].sort_values()
    st.bar_chart(chart_df)

    csv = final_table.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Unduh Hasil (CSV)", csv, "hasil_perangkingan_cocoso.csv", "text/csv")

# --- TAB TENTANG METODE ---------------------------------------------------------
with tab_info:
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

**Cara pakai aplikasi ini:**
1. Buka tab **➕ Tambah Laptop** — pilih dari katalog contoh atau isi spesifikasi & harga sendiri (konfigurasi nyata apa pun yang ingin dibandingkan).
2. Buka tab **📋 Daftar & Kriteria** — cek/edit daftar laptop, pilih kriteria yang ingin disertakan beserta bobot dan tipenya.
3. Lihat tahapan hitungnya di tab **🧮 Proses Perhitungan**.
4. Lihat laptop terbaik di tab **🏆 Hasil & Perangkingan**.

**Referensi:**
Yazdani, M., Zarate, P., Zavadskas, E.K., & Turskis, Z. (2019). *A Combined Compromise
Solution (CoCoSo) method for multi-criteria decision-making problems.* Management
Decision, 57(9), 2501-2519.
""")

st.markdown("---")
st.caption("Dikembangkan dari Laporan SPK CoCoSo — A'an Abdul Nidhom (E41240241), Politeknik Negeri Jember, 2026")