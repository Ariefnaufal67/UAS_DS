"""Pembersihan data. Dipakai notebook dan aplikasi Streamlit (harus ikut di-upload ke GitHub)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "ingin_pindah_kerja"
# ID unik, kode berkardinalitas tinggi, tanggal, dan kolom rawan leakage
DROP_COLS = ["id_peserta", "kode_kota", "tanggal_daftar", "kode_departemen_asal", "sudah_ajukan_resign"]

NUM_COLS = ["indeks_pembangunan_kota", "lama_pengalaman_thn", "jeda_pindah_kerja_thn", "jam_pelatihan",
            "skor_tes_awal", "jumlah_modul_selesai", "skor_kepuasan_kerja", "persentase_kenaikan_gaji",
            "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta"]
ORD_CATS = {
    "pendidikan": ["SD", "SMA", "S1", "S2", "S3"],
    "ukuran_perusahaan": ["Tidak diketahui", "<10", "10-49", "50-99", "100-500", "500-999",
                          "1000-4999", "5000-9999", "10000+"],
    "akses_lamaran_linkedin": ["Tidak Pernah", "Kadang", "Sering"],
}
OHE_COLS = ["jenis_kelamin", "pengalaman_relevan", "status_kuliah", "jurusan", "tipe_perusahaan",
            "sumber_info", "kegiatan_ekstrakurikuler", "sertifikasi_it"]
FEATURES = NUM_COLS + list(ORD_CATS) + OHE_COLS

PLACEHOLDERS = {"?", "-", "tidak diisi", "", "nan"}
CANON = {v.lower(): v for v in [
    "Laki-laki", "Perempuan", "Lainnya", "Ada", "Tidak ada", "Tidak kuliah", "Kuliah penuh waktu",
    "Kuliah paruh waktu", "SD", "SMA", "S1", "S2", "S3", "STEM", "Humaniora", "Bisnis", "Seni",
    "Tanpa jurusan", "LinkedIn", "Instagram", "Teman", "Website kampus", "Iklan"]}


def _text(value):
    if pd.isna(value):
        return np.nan
    value = str(value).strip()
    if value.lower() in PLACEHOLDERS:
        return np.nan
    return CANON.get(value.lower(), value)


def _years(value):
    if pd.isna(value):
        return np.nan
    value = str(value).lower().replace("tahun", "").strip()
    special = {"<1": 0, ">20": 21, ">4": 5, "belum pernah": 0}
    if value in special:
        return float(special[value])
    return pd.to_numeric(value, errors="coerce")


def clean_values(df):
    """Aturan tetap (tidak belajar dari data), aman diterapkan ke data apa pun."""
    out = df.copy()
    for col in list(ORD_CATS) + OHE_COLS:
        out[col] = out[col].map(_text).astype(object)
    # 'Oct-49' adalah '10-49' yang rusak karena dibaca sebagai tanggal oleh spreadsheet
    out["ukuran_perusahaan"] = out["ukuran_perusahaan"].replace("Oct-49", "10-49").fillna("Tidak diketahui")
    out["tipe_perusahaan"] = out["tipe_perusahaan"].fillna("Tidak diketahui")
    cert = out["sertifikasi_it"]
    out["sertifikasi_it"] = cert.where(cert.isin(["Tidak Ada", "Data Science Bootcamp"]) | cert.isna(),
                                       "Sertifikasi lain")
    for col in ["lama_pengalaman_thn", "jeda_pindah_kerja_thn"]:
        out[col] = out[col].map(_years)
    for col in NUM_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    # Indeks > 1 tampak salah skala 10x (mis. 9.2 -> 0.92)
    idx = out["indeks_pembangunan_kota"]
    out["indeks_pembangunan_kota"] = idx.where(~(idx > 1), idx / 10)
    out.loc[out["jam_pelatihan"] < 0, "jam_pelatihan"] = np.nan
    out.loc[out["skor_tes_awal"] > 100, "skor_tes_awal"] = np.nan
    out.loc[out["estimasi_gaji_bulanan_juta"] <= 0, "estimasi_gaji_bulanan_juta"] = np.nan
    return out[FEATURES]


class Cleaner(BaseEstimator, TransformerMixin):
    """Membersihkan nilai lalu capping outlier IQR; batas IQR hanya dipelajari saat fit (data latih)."""
    CAP_COLS = ["jam_pelatihan", "jumlah_modul_selesai", "estimasi_gaji_bulanan_juta"]

    def fit(self, X, y=None):
        data = clean_values(X)
        self.bounds_ = {}
        for col in self.CAP_COLS:
            q1, q3 = data[col].quantile([0.25, 0.75])
            self.bounds_[col] = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
        return self

    def transform(self, X):
        data = clean_values(X)
        for col, (low, high) in self.bounds_.items():
            data[col] = data[col].clip(low, high)
        return data
