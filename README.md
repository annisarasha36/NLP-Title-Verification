# NLP Agent untuk Verifikasi Kemiripan Judul Tugas Akhir Menggunakan IndoBERT

Project UAS mata kuliah Natural Language Processing (NLP).

Aplikasi Streamlit untuk membantu pemeriksaan awal kemiripan judul tugas akhir dengan membandingkan judul yang dimasukkan pengguna terhadap 100 judul referensi asli. Sistem juga menyediakan perbandingan dua judul secara langsung serta halaman evaluasi eksperimen.

## Latar belakang

Kesamaan metode atau algoritma tidak selalu menunjukkan kesamaan substansi penelitian. Contohnya, klasifikasi jenis sampah dan klasifikasi jenis jerawat dapat sama-sama menggunakan CNN, tetapi objek penelitiannya berbeda.

Project ini mengembangkan pendekatan berbasis IndoBERT dengan representasi Research Focus untuk memprioritaskan topik, objek, dan tujuan penelitian. Hasilnya dibandingkan dengan Full Title dan Hybrid Similarity.

## Fitur aplikasi

- **Dashboard:** ringkasan model, metode, threshold, dan pencarian kata kunci dalam 100 judul referensi.
- **Verifikasi Judul:** pencarian judul referensi teratas berdasarkan cosine similarity serta indikasi kemiripan.
- **Perbandingan Judul:** membandingkan dua judul secara langsung dengan tiga metode.
- **Evaluasi Model:** hasil calibration set, hasil held-out test, grafik metrik, confusion matrix, dan unduh CSV evaluasi.
- **Tentang Project:** penjelasan metodologi, teknologi, sumber dataset, dan keterbatasan sistem.

## Dataset

| Dataset | Jumlah | Kegunaan |
|---|---:|---|
| Referensi asli | 100 judul | Database pencarian aplikasi |
| Calibration set | 30 pasangan | Pengembangan aturan ekstraksi dan optimasi parameter |
| Held-out test set | 30 pasangan | Evaluasi konfigurasi yang telah dikunci |

Dataset evaluasi terdiri dari 30 pasangan berlabel mirip dan 30 pasangan berlabel tidak mirip. Label 1 berarti mirip secara substantif dan label 0 berarti tidak mirip. Label usulan AI telah ditinjau dan disetujui pengguna; anotasi bukan hasil penilaian independen oleh beberapa ahli.

Empat pasangan menggunakan dua judul asli, sedangkan 56 pasangan menggunakan judul hipotetis buatan AI sebagai salah satu judulnya. Setiap subset berisi 15 pasangan per kelas, dengan 28 pasangan hipotetis dan dua pasangan asli. Judul hipotetis tidak dimasukkan ke database pencarian Streamlit.

Calibration dan test set dibagi berdasarkan kelompok penelitian. Pemeriksaan menunjukkan nol tumpang tindih kelompok dan nol tumpang tindih judul setelah normalisasi sederhana. Pemeriksaan tersebut tidak menjamin ketiadaan seluruh kemiripan semantik lintas subset.

Dataset UTS sebelumnya (120 pasangan) tidak digunakan sebagai dasar angka evaluasi final UAS karena definisi kemiripannya berbeda.

## Metodologi

```mermaid
flowchart TD
    A[Input judul] --> B[Normalisasi Unicode dan spasi]
    B --> C[Full Title]
    B --> D[Research Focus berbasis aturan]
    C --> E[Pretrained IndoBERT]
    D --> E
    E --> F[Masked Mean Pooling]
    F --> G[Cosine Similarity]
    G --> H[Full Title / Research Focus / Hybrid]
    H --> I[Ranking dan indikasi berdasarkan threshold]
```

1. **Normalisasi teks:** Unicode NFC, merapikan whitespace, serta mempertahankan informasi asli.
2. **Research Focus Extraction:** aturan Regex mengenali sejumlah pola metode di awal atau akhir judul. Jika konteks tidak aman untuk dihapus, judul lengkap dipertahankan.
3. **Tokenisasi:** menggunakan tokenizer IndoBERT dengan max length 128. Pada dataset eksperimen, seluruh judul berada di bawah batas tersebut.
4. **Ekstraksi embedding:** pretrained `indobenchmark/indobert-base-p1`, tanpa fine-tuning. Last hidden state diringkas dengan masked mean pooling menjadi vektor 768 dimensi. Token padding tidak dihitung.
5. **Similarity:** cosine similarity dihitung antara embedding dua judul atau embedding judul pengguna dengan seluruh referensi.
6. **Klasifikasi:** skor yang mencapai threshold metode diberi status terindikasi mirip. Status tersebut adalah indikasi awal, bukan keputusan plagiarisme atau kelayakan akademik.

### Konfigurasi eksperimen

| Metode | Bobot Full Title | Bobot Focus | Threshold |
|---|---:|---:|---:|
| Full Title | 1.0 | 0.0 | 0.75 |
| Research Focus (default) | 0.0 | 1.0 | 0.79 |
| Hybrid | 0.1 | 0.9 | 0.77 |

Hybrid menggunakan rumus `S_hybrid = alpha * S_full + (1 - alpha) * S_focus`.

Parameter ditetapkan menggunakan grid search pada calibration set. Research Focus dipilih sebelum melihat hasil test karena F1-score calibration set setara dengan Hybrid, dengan pendekatan yang lebih sederhana. Parameter tidak dituning ulang menggunakan test set.

## Hasil evaluasi

### Calibration set (30 pasangan)

| Metode | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Full Title | 0.7333 | 0.7692 | 0.6667 | 0.7143 |
| Research Focus | 0.8333 | 0.9167 | 0.7333 | 0.8148 |
| Hybrid | 0.8333 | 0.9167 | 0.7333 | 0.8148 |

ROC-AUC awal pada calibration set: Full Title 0.7111 dan Research Focus 0.8533.

### Held-out test set (30 pasangan)

| Metode | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Full Title | 0.7667 | 0.9000 | 0.6000 | 0.7200 | 0.6889 |
| Research Focus | 0.7000 | 0.8750 | 0.4667 | 0.6087 | 0.7867 |
| Hybrid | 0.7333 | 0.8889 | 0.5333 | 0.6667 | 0.7733 |

Confusion matrix Research Focus, dengan urutan baris aktual dan kolom prediksi [0, 1]:

| Aktual / Prediksi | Tidak mirip | Mirip |
|---|---:|---:|
| Tidak mirip | 14 | 1 |
| Mirip | 8 | 7 |

Research Focus menghasilkan ROC-AUC tertinggi pada test set, tetapi Full Title menghasilkan F1-score dan Accuracy tertinggi pada threshold yang telah ditentukan. Ketiga metode memiliki satu false positive. Penelitian ini tidak menyimpulkan bahwa Research Focus unggul pada seluruh metrik.

### Contoh demonstrasi retrieval

Query: **Klasifikasi Jenis Sampah Rumah Tangga Menggunakan Metode Convolutional Neural Network (CNN)**.

| Pendekatan | Threshold | Referensi terindikasi mirip |
|---|---:|---:|
| Baseline aplikasi lama | 0.60 | 51 dari 100 |
| Full Title baru | 0.75 | 5 dari 100 |
| Research Focus | 0.79 | 1 dari 100 |
| Hybrid | 0.77 | 1 dari 100 |

Satu hasil pada Research Focus dan Hybrid adalah judul yang identik dengan input. Temuan ini merupakan pengamatan pada satu kasus, bukan pengukuran akurasi retrieval secara keseluruhan. Perubahan jumlah hasil dipengaruhi representasi teks dan threshold.

## Teknologi dan lingkungan

- Python 3.11.9 (lokal, Windows)
- PyTorch 2.14.1+cpu
- Hugging Face Transformers 5.24.1
- NumPy 2.4.6
- Pandas 3.1.2
- Scikit-learn 1.9.1
- Streamlit 1.69.0
- Altair 6.4.0

Eksperimen dilakukan pada Google Colab; aplikasi dijalankan pada laptop lokal menggunakan CPU dan VS Code. Versi dependency berasal dari environment yang dilaporkan berhasil menjalankan project, bukan hasil verifikasi instalasi baru.

## Struktur project

```text
streamlit_app_v2/
├── .streamlit/
│   └── config.toml
├── configs/
│   └── model_config.json
├── data/
│   ├── reference_titles.csv
│   └── reference_embeddings.npz
├── evaluation/
│   ├── best_configurations.csv
│   ├── evaluation_summary.json
│   ├── test_evaluation.csv
│   └── threshold_optimization.csv
├── app.py
├── nlp_engine.py
├── preprocessing.py
├── check_assets.py
├── test_engine.py
├── test_retrieval.py
├── test_comparison.py
├── test_final.py
├── requirements.txt
└── README.md
```

## Cara menjalankan aplikasi

Pastikan seluruh application assets tersedia dengan struktur direktori di atas.

### Menggunakan virtual environment yang sudah tersedia

Buka PowerShell di folder project:

```powershell
cd D:\NLP\streamlit_app_v2
& "D:\NLP\streamlit_app\.venv\Scripts\Activate.ps1"
python check_assets.py
python -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit, biasanya http://localhost:8501.

### Menyiapkan environment baru (opsional)

Gunakan Python 3.11, lalu:

```powershell
py -3.11 -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

Jika wheel PyTorch CPU dengan versi yang dipin tidak ditemukan, gunakan distribusi CPU dari kanal resmi PyTorch terlebih dahulu. Ketersediaan wheel dan instalasi dari environment kosong belum diuji dalam project ini. Jangan mengganti versi secara sembarangan pada environment demo yang sudah berfungsi.

NLP Engine secara default menggunakan cache model lokal. Apabila cache belum tersedia, koneksi internet dapat digunakan untuk memuat model sekali:

```powershell
python -c "from nlp_engine import NLPEngine; NLPEngine(local_files_only=False)"
```

Model akan diunduh melalui Hugging Face. Setelah cache tersedia, jalankan aplikasi seperti biasa. Embedding referensi sudah tersimpan sehingga tidak dihitung ulang setiap kali pengguna melakukan pencarian.

## Pengujian

Jalankan perintah berikut dari folder project:

```powershell
python check_assets.py
python test_engine.py
python test_retrieval.py
python test_comparison.py
python test_final.py
```

Hasil yang dilaporkan: validasi asset, konsistensi embedding (sampel), retrieval, ranking, perbandingan langsung, simetri, input kosong, dan input terlalu panjang semuanya PASS. Pengujian UI dilakukan selama pengembangan; pengujian offline penuh dan instalasi bersih belum diverifikasi. Untuk demonstrasi video, gunakan environment yang sudah terbukti berfungsi.

## Keterbatasan

- IndoBERT digunakan sebagai feature extractor tanpa fine-tuning.
- Research Focus berbasis aturan dan belum menangani semua struktur judul, typo, atau sinonim.
- Dataset evaluasi kecil dan didominasi pasangan yang menggunakan judul hipotetis buatan AI. Hasil tidak dapat digeneralisasikan ke seluruh penelitian nyata.
- Threshold klasifikasi pasangan belum divalidasi secara menyeluruh untuk retrieval terhadap 100 referensi.
- Research Focus dapat melewatkan pasangan substantif yang mirip; pada test set terdapat delapan false negative.
- Sistem bukan alat penentu plagiarisme, kebaruan penelitian, atau persetujuan resmi judul. Penilaian akademik tetap membutuhkan pemeriksaan manusia.

## Kesimpulan

Aplikasi mengimplementasikan pipeline NLP dari normalisasi judul, ekstraksi Research Focus, pretrained IndoBERT dan masked mean pooling hingga retrieval serta klasifikasi berbasis cosine similarity. Pengembangan Research Focus memberi indikasi peningkatan kemampuan pemisahan skor pada dataset evaluasi yang terbatas, sementara performa klasifikasi pada threshold yang dikunci masih menjadi keterbatasan. Aplikasi ditujukan untuk membantu pemeriksaan awal dan demonstrasi akademik.

## Referensi teknis

- Model IndoBERT: https://huggingface.co/indobenchmark/indobert-base-p1
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- Streamlit: https://docs.streamlit.io/
- PyTorch: https://pytorch.org/
- Scikit-learn: https://scikit-learn.org/
