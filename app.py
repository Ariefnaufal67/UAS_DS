import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="💼", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "model.joblib")


bundle = load_model()
model, meta = bundle["model"], bundle["meta"]
UNKNOWN = "Tidak diketahui"

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(f"Peserta pelatihan Data Science · Model: {meta['nama']} (hyperparameter tuning)")
tab_pred, tab_model, tab_info = st.tabs(["Prediksi", "Performa model", "Penjelasan fitur"])

with tab_pred:
    with st.form("form"):
        a, b, c = st.columns(3)
        a.subheader("Profil")
        data = {
            "jenis_kelamin": a.selectbox("Jenis kelamin", ["Laki-laki", "Perempuan", "Lainnya", UNKNOWN]),
            "pendidikan": a.selectbox("Pendidikan", ["SD", "SMA", "S1", "S2", "S3"], index=2),
            "jurusan": a.selectbox("Jurusan", ["STEM", "Humaniora", "Bisnis", "Seni", "Tanpa jurusan", "Lainnya"]),
            "status_kuliah": a.selectbox("Status kuliah", ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"]),
            "indeks_pembangunan_kota": a.slider("Indeks pembangunan kota", 0.40, 0.95, 0.90, 0.001, format="%.3f"),
            "jarak_rumah_ke_kantor_km": a.slider("Jarak rumah ke kantor (km)", 1, 60, 30),
            "kegiatan_ekstrakurikuler": a.selectbox("Ekstrakurikuler", ["Tidak Ada", "Olahraga", "Relawan", "Seni"]),
        }
        b.subheader("Pekerjaan")
        data.update({
            "pengalaman_relevan": b.selectbox("Pengalaman relevan", ["Ada", "Tidak ada"]),
            "lama_pengalaman_thn": b.selectbox("Lama pengalaman (tahun)",
                                               ["<1"] + [str(i) for i in range(1, 21)] + [">20"], index=8),
            "tipe_perusahaan": b.selectbox("Tipe perusahaan", ["Swasta (PT)", "Startup berpendanaan",
                                           "Startup tahap awal", "Sektor publik", "LSM", "Lainnya", UNKNOWN]),
            "ukuran_perusahaan": b.selectbox("Ukuran perusahaan", ["<10", "10-49", "50-99", "100-500", "500-999",
                                             "1000-4999", "5000-9999", "10000+", UNKNOWN], index=3),
            "jeda_pindah_kerja_thn": b.selectbox("Jeda pindah kerja (tahun)",
                                                 ["Belum pernah", "1", "2", "3", "4", ">4"], index=1),
            "estimasi_gaji_bulanan_juta": b.number_input("Estimasi gaji bulanan (juta Rp)", 0.1, 100.0, 18.0, 0.5),
            "persentase_kenaikan_gaji": b.slider("Kenaikan gaji (%)", 0.0, 20.0, 11.0, 0.1),
            "skor_kepuasan_kerja": b.slider("Skor kepuasan kerja", 30.0, 90.0, 70.0, 0.1),
        })
        c.subheader("Pelatihan & aktivitas")
        data.update({
            "jam_pelatihan": c.number_input("Jam pelatihan", 0, 400, 47),
            "jumlah_modul_selesai": c.number_input("Modul selesai", 0, 44, 6),
            "skor_tes_awal": c.slider("Skor tes awal", 0.0, 100.0, 62.0, 0.1),
            "sumber_info": c.selectbox("Sumber informasi", ["LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan"]),
            "sertifikasi_it": c.selectbox("Sertifikasi IT", ["Tidak Ada", "Data Science Bootcamp", "Sertifikasi lain"]),
            "akses_lamaran_linkedin": c.selectbox("Akses lamaran di LinkedIn", ["Tidak Pernah", "Kadang", "Sering"]),
        })
        submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if submitted:
        row = {k: (None if v == UNKNOWN else v) for k, v in data.items()}
        X = pd.DataFrame([row])[meta["fitur"]]
        proba = float(model.predict_proba(X)[0, 1])
        if model.predict(X)[0] == 1:
            st.warning("**Hasil: berpotensi INGIN pindah kerja**")
        else:
            st.success("**Hasil: cenderung TIDAK ingin pindah kerja**")
        st.metric("Skor kecenderungan pindah", f"{proba:.1%}")
        st.progress(proba)
        st.caption("Skor berasal dari model dengan pembobotan kelas, bukan probabilitas terkalibrasi. "
                   "Gunakan sebagai bahan pertimbangan, bukan keputusan tunggal.")

with tab_model:
    cols = st.columns(5)
    for col, (name, value) in zip(cols, meta["metrik"].items()):
        col.metric(name, f"{value:.3f}")
    st.subheader("Fitur paling berpengaruh")
    imp = pd.Series(meta["importance"]).sort_values(ascending=False).head(10)
    st.bar_chart(imp, horizontal=True, x_label="Penurunan F1 (permutation importance)", sort=False)
    st.subheader("Perbandingan 9 model")
    st.dataframe(pd.DataFrame(meta["perbandingan"]).round(4), hide_index=True, width="stretch")
    st.caption("Skenario Direct masih memakai kolom berisiko leakage (sudah_ajukan_resign) dan data berduplikat, "
               "sehingga tidak sebanding langsung dengan skenario lain.")

with tab_info:
    st.table(pd.DataFrame([
        ("indeks_pembangunan_kota", "Tingkat pembangunan kota asal (0–1)"),
        ("jenis_kelamin, pendidikan, jurusan, status_kuliah", "Latar belakang peserta"),
        ("pengalaman_relevan, lama_pengalaman_thn", "Pengalaman kerja"),
        ("tipe_perusahaan, ukuran_perusahaan", "Perusahaan saat ini"),
        ("jeda_pindah_kerja_thn", "Selisih tahun antara pekerjaan sebelumnya dan sekarang"),
        ("estimasi_gaji_bulanan_juta, persentase_kenaikan_gaji", "Kompensasi"),
        ("skor_kepuasan_kerja", "Kepuasan terhadap pekerjaan saat ini"),
        ("jarak_rumah_ke_kantor_km", "Jarak ke tempat kerja"),
        ("jam_pelatihan, jumlah_modul_selesai, skor_tes_awal", "Aktivitas pelatihan"),
        ("sumber_info, sertifikasi_it, kegiatan_ekstrakurikuler", "Informasi tambahan"),
        ("akses_lamaran_linkedin", "Frekuensi mengakses lowongan di LinkedIn"),
    ], columns=["Fitur", "Keterangan"]))
