# MLQualitasBuah
Pendeteksi Kualitas Qualitas buah.

## Jalankan secara lokal

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy gratis agar dapat diakses publik

1. Buat akun GitHub dan Streamlit Community Cloud:
   - https://github.com
   - https://share.streamlit.io
2. Unggah app ini ke GitHub. Pastikan file berikut ikut terunggah:
   - `app.py`
   - `requirements.txt`
   - `Models/fruit_quality.keras`
   - `Models/class_names.json`
3. Login ke Streamlit Community Cloud menggunakan akun GitHub.
4. Pilih **Create app** atau **Deploy a public app**.
5. Isi:
   - Repository: repository proyek MLQualitasBuah
   - Branch: `main`
   - Main file path: `app.py`
6. Pilih **Deploy**.
7. Buka alamat publik yang diberikan Streamlit, biasanya berbentuk:
   `https://nama-aplikasi.streamlit.app`

Repository harus berisi model dan label agar aplikasi dapat dijalankan. Folder `Dataset/` tidak diperlukan untuk deployment dan sudah tercantum dalam `.gitignore`.
