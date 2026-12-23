from pathlib import Path
import json

import pandas as pd
import streamlit as st
import altair as alt

from nlp_engine import NLPEngine


BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="NLP Title Verification",
    page_icon="📚",
    layout="wide"
)

st.markdown(
    """
    <style>

    /* Main content */
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 18px;
    }

    /* Bordered containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-radius: 14px;
        box-shadow: 0 2px 8px rgba(15, 35, 55, 0.04);
    }

    /* Metric values */
    div[data-testid="stMetricValue"] {
        font-weight: 650;
    }

    /* Buttons */
    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 600;
        min-height: 42px;
    }

    /* Text areas */
    textarea {
        border-radius: 10px !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_resource
def load_engine():
    return NLPEngine(local_files_only=False)


@st.cache_data
def load_reference_titles():
    return pd.read_csv(
        BASE_DIR / "data/reference_titles.csv"
    )


with open(
    BASE_DIR / "configs/model_config.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

references = load_reference_titles()

methods = [
    "Research Focus",
    "Full Title",
    "Hybrid"
]

default_method = config["selected_method"]

def show_dashboard():

    st.title("Dashboard")

    st.write(
        "Verifikasi kemiripan judul tugas akhir "
        "berdasarkan substansi penelitian."
    )

    # Summary cards
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Judul Referensi",
        len(references),
        border=True
    )

    col2.metric(
        "Metode Similarity",
        len(methods),
        border=True
    )

    col3.metric(
        "Threshold Utama",
        f"{config['configurations'][default_method]['threshold']:.2f}",
        border=True
    )

    st.subheader("Metode Pemeriksaan")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown(
                "#### :material/target: Research Focus"
            )

            st.caption("Pendekatan utama")

            st.write(
                "Memprioritaskan topik, objek, dan "
                "tujuan penelitian."
            )

            st.metric("Threshold", "0.79")

    with col2:

        with st.container(border=True):

            st.markdown(
                "#### :material/description: Full Title"
            )

            st.caption("Baseline")

            st.write(
                "Membandingkan seluruh informasi "
                "dalam judul penelitian."
            )

            st.metric("Threshold", "0.75")

    with col3:

        with st.container(border=True):

            st.markdown(
                "#### :material/merge: Hybrid"
            )

            st.caption("Kombinasi")

            st.write(
                "Menggabungkan Full Title dan "
                "Research Focus Similarity."
            )

            st.metric("Threshold", "0.77")

    st.divider()

    st.subheader("Database Judul Tugas Akhir")

    # Search reference titles
    keyword = st.text_input(
        "Cari judul referensi",
        placeholder="Contoh: klasifikasi, CNN, chatbot..."
    )

    displayed = references.copy()

    if keyword.strip():

        displayed = displayed[
            displayed["Judul"].str.contains(
                keyword.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    st.caption(
        f"Menampilkan {len(displayed)} "
        f"dari {len(references)} judul referensi asli."
    )

    st.dataframe(
        displayed[["id", "Judul", "Tahun"]],
        hide_index=True,
        column_config={
            "id": "ID",
            "Judul": "Judul Tugas Akhir",
            "Tahun": "Tahun"
        },
        width="stretch",
        height=420
    )

def show_verification():

    st.title("Verifikasi Judul")

    st.write(
        "Masukkan judul penelitian untuk mencari "
        "kemiripannya dengan database judul tugas akhir."
    )

    with st.form("verification_form"):

        title = st.text_area(
            "Judul Tugas Akhir",
            placeholder="Masukkan judul penelitian...",
            height=120
        )

        col1, col2 = st.columns(2)

        with col1:

            method = st.selectbox(
                "Metode Similarity",
                methods,
                index=methods.index(default_method)
            )

        with col2:

            top_k = st.selectbox(
                "Jumlah hasil ditampilkan",
                [5, 10, 20, 50, 100],
                index=0
            )

        submitted = st.form_submit_button(
            "Periksa Kemiripan",
            type="primary"
        )

    if submitted:

        st.session_state.pop("retrieval_result", None)

        if not title.strip():

            st.warning("Judul tidak boleh kosong.")

        else:

            try:

                with st.spinner("Menganalisis judul..."):

                    engine = load_engine()

                    result = engine.search_titles(
                        title=title,
                        method=method,
                        top_k=top_k
                    )

                st.session_state["retrieval_result"] = result

            except Exception as error:

                st.error(f"Terjadi kesalahan: {error}")

    result = st.session_state.get("retrieval_result")

    if result is None:
        return

    st.divider()

    st.subheader("Hasil Verifikasi")

    st.caption(
        f"Metode: {result['method']} | "
        f"Threshold: {result['threshold']:.2f}"
    )

    st.markdown("**Judul yang diperiksa**")
    st.write(result["query"])

    st.markdown("**Research Focus**")
    st.info(result["research_focus"])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Similarity Tertinggi",
        f"{result['highest_similarity']:.4f}",
        border=True
    )

    col2.metric(
        "Referensi Terindikasi Mirip",
        result["similar_count"],
        border=True
    )

    col3.metric(
        "Total Referensi",
        result["total_references"],
        border=True
    )

    if result["similar_count"] > 0:

        st.warning(result["status"])

    else:

        st.success(result["status"])

    st.subheader("Judul Referensi Teratas")

    results = result["results"]

    # Tampilkan lima hasil teratas sebagai kartu
    for _, row in results.head(5).iterrows():

        with st.container(border=True):

            col1, col2 = st.columns([4, 1.2])

            score = float(row["cosine_similarity"])

            with col1:

                st.caption(
                    f"Ranking {int(row['rank'])} "
                    f"• Tahun {row['Tahun']}"
                )

                st.markdown(f"**{row['Judul']}**")

                if row["prediction"] == 1:

                    st.badge(
                        "Terindikasi Mirip",
                        color="orange"
                    )

                else:

                    st.badge(
                        "Tidak Terindikasi Mirip",
                        color="green"
                    )

            with col2:

                st.caption("Cosine Similarity")

                st.markdown(f"### {score:.4f}")

            if score >= 0:

                st.progress(min(score, 1.0))

            with st.expander("Lihat Research Focus"):

                st.write(row["research_focus"])

    # Hasil tambahan ditampilkan sebagai tabel
    if len(results) > 5:

        st.subheader("Referensi Lainnya")

        remaining = results.iloc[5:][[
            "rank",
            "Judul",
            "Tahun",
            "cosine_similarity",
            "status"
        ]].copy()

        remaining["cosine_similarity"] = (
            remaining["cosine_similarity"]
            .map(lambda score: f"{score:.4f}")
        )

        st.dataframe(
            remaining,
            hide_index=True,
            width="stretch"
        )

    st.caption(
        f"Menampilkan {len(results)} hasil teratas "
        f"dari {result['total_references']} "
        "judul yang dibandingkan."
    )

    st.caption(
        "Status kemiripan merupakan indikasi awal, "
        "bukan keputusan final kelayakan atau "
        "duplikasi judul penelitian."
    )

def show_comparison():

    st.title("Perbandingan Judul")

    st.write(
        "Bandingkan kemiripan dua judul tugas akhir "
        "menggunakan IndoBERT."
    )

    with st.form("comparison_form"):

        col1, col2 = st.columns(2)

        with col1:

            title_1 = st.text_area(
                "Judul Pertama",
                placeholder="Masukkan judul pertama...",
                height=150
            )

        with col2:

            title_2 = st.text_area(
                "Judul Kedua",
                placeholder="Masukkan judul kedua...",
                height=150
            )

        method = st.selectbox(
            "Metode Similarity",
            methods,
            index=methods.index(default_method)
        )

        submitted = st.form_submit_button(
            "Bandingkan Judul",
            type="primary"
        )

    if submitted:

        st.session_state.pop("comparison_result", None)

        if not title_1.strip() or not title_2.strip():

            st.warning(
                "Kedua judul harus diisi."
            )

        else:

            try:

                with st.spinner("Membandingkan judul..."):

                    engine = load_engine()

                    result = engine.compare_titles(
                        title_1,
                        title_2,
                        method=method
                    )

                st.session_state["comparison_result"] = result

            except Exception as error:

                st.error(f"Terjadi kesalahan: {error}")

    result = st.session_state.get("comparison_result")

    if result is None:
        return

    st.divider()

    st.subheader("Hasil Perbandingan")

    st.caption(
        f"Metode: {result['method']}"
    )

    # Summary cards
    col1, col2 = st.columns(2)

    col1.metric(
        "Cosine Similarity",
        f"{result['similarity']:.4f}",
        border=True
    )

    col2.metric(
        "Threshold",
        f"{result['threshold']:.4f}",
        border=True
    )

    # Similarity result
    with st.container(border=True):

        score = float(result["similarity"])

        if score >= 0:

            st.progress(min(score, 1.0))

        if result["prediction"] == 1:

            st.badge(
                "Terindikasi Mirip",
                color="orange"
            )

        else:

            st.badge(
                "Tidak Terindikasi Mirip",
                color="green"
            )

        st.caption(
            f"Threshold klasifikasi: "
            f"{result['threshold']:.2f}"
        )

    st.subheader("Detail Perbandingan Judul")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("#### Judul Pertama")

            st.write(result["title_1"])

            st.divider()

            st.markdown("**Research Focus**")

            st.info(result["focus_1"])

    with col2:

        with st.container(border=True):

            st.markdown("#### Judul Kedua")

            st.write(result["title_2"])

            st.divider()

            st.markdown("**Research Focus**")

            st.info(result["focus_2"])

    st.caption(
        "Hasil merupakan indikasi kemiripan berdasarkan "
        "model, bukan penentu mutlak duplikasi atau "
        "kelayakan judul penelitian."
    )

def show_evaluation():

    st.title("Evaluasi Model")

    st.write(
        "Analisis dan perbandingan performa Full Title, "
        "Research Focus, dan Hybrid Similarity."
    )

    evaluation_dir = BASE_DIR / "evaluation"

    test_results = pd.read_csv(
        evaluation_dir / "test_evaluation.csv"
    )

    calibration_results = pd.read_csv(
        evaluation_dir / "best_configurations.csv"
    )

    with open(
        evaluation_dir / "evaluation_summary.json",
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    selected_method = summary["selected_method"]

    selected_result = test_results[
        test_results["method"] == selected_method
    ].iloc[0]

    # Performance overview
    st.subheader("Performa Pendekatan Utama")

    st.caption(
        f"{selected_method} — Held-Out Test Set"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{selected_result['accuracy']:.2%}",
        border=True
    )

    col2.metric(
        "F1-score",
        f"{selected_result['f1_score']:.4f}",
        border=True
    )

    col3.metric(
        "ROC-AUC",
        f"{selected_result['roc_auc']:.4f}",
        border=True
    )

    st.divider()

    tab1, tab2, tab3 = st.tabs([
        "Performance Comparison",
        "Confusion Matrix",
        "Detail Eksperimen"
    ])

    # ======================================
    # TAB 1 - PERFORMANCE COMPARISON
    # ======================================

    with tab1:

        with st.container(border=True):

            st.subheader("Perbandingan Performa")

            metric_options = {
                "Accuracy": "accuracy",
                "Precision": "precision",
                "Recall": "recall",
                "F1-score": "f1_score",
                "ROC-AUC": "roc_auc"
            }

            selected_metric = st.selectbox(
                "Metrik Evaluasi",
                list(metric_options.keys()),
                index=4
            )

            metric = metric_options[selected_metric]

            chart = alt.Chart(test_results).encode(

                x=alt.X(
                    f"{metric}:Q",
                    title=selected_metric,
                    scale=alt.Scale(domain=[0, 1])
                ),

                y=alt.Y(
                    "method:N",
                    title=None,
                    sort=[
                        "Full Title",
                        "Research Focus",
                        "Hybrid"
                    ]
                ),

                color=alt.Color(
                    "method:N",
                    scale=alt.Scale(
                        domain=[
                            "Full Title",
                            "Research Focus",
                            "Hybrid"
                        ],
                        range=[
                            "#64748B",
                            "#0D9488",
                            "#6366F1"
                        ]
                    ),
                    legend=None
                )
            )

            bars = chart.mark_bar(
                cornerRadius=5,
                size=32
            )

            labels = chart.mark_text(
                align="left",
                dx=5
            ).encode(
                text=alt.Text(
                    f"{metric}:Q",
                    format=".4f"
                ),
                color=alt.value("#102638")
            )

            left, center, right = st.columns([1, 2, 1])

            st.altair_chart(
                (bars + labels).properties(
                    height=200
                ),
                width="stretch"
            )

        st.info(
            "Research Focus menghasilkan ROC-AUC "
            "tertinggi pada test set. Namun, Full Title "
            "menghasilkan Accuracy dan F1-score "
            "tertinggi pada threshold yang ditetapkan."
        )

    # ======================================
    # TAB 2 - CONFUSION MATRIX
    # ======================================

    with tab2:

        with st.container(border=True):

            st.subheader("Confusion Matrix")

            matrix_method = st.selectbox(
                "Pilih Metode",
                methods,
                key="matrix_method"
            )

            matrix = summary[
                "confusion_matrices"
            ][matrix_method]

            labels = ["Tidak Mirip", "Mirip"]

            matrix_data = pd.DataFrame([
                {
                    "Aktual": labels[i],
                    "Prediksi": labels[j],
                    "Jumlah": matrix[i][j]
                }
                for i in range(2)
                for j in range(2)
            ])

            base = alt.Chart(matrix_data).encode(

                x=alt.X(
                    "Prediksi:N",
                    sort=labels,
                    title="Predicted Label",
                    axis=alt.Axis(labelAngle=0)
                ),

                y=alt.Y(
                    "Aktual:N",
                    sort=labels,
                    title="True Label"
                )
            )

            heatmap = base.mark_rect(
                cornerRadius=5
            ).encode(

                color=alt.Color(
                    "Jumlah:Q",
                    scale=alt.Scale(
                        domain=[0, 15],
                        range=[
                            "#E7F5F2",
                            "#0D9488"
                        ]
                    ),
                    legend=None
                ),

                tooltip=[
                    "Aktual",
                    "Prediksi",
                    "Jumlah"
                ]
            )

            text = base.mark_text(
                fontSize=26,
                fontWeight="bold"
            ).encode(

                text="Jumlah:Q",

                color=alt.condition(
                    alt.datum.Jumlah >= 10,
                    alt.value("#FFFFFF"),
                    alt.value("#102638")
                )
            )

            left, center, right = st.columns([1, 2, 1])

            with center:

                st.altair_chart(
                    (heatmap + text).properties(
                        height=300
                    ),
                    width="stretch"
                )

        tn, fp = matrix[0]
        fn, tp = matrix[1]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("True Negative", tn, border=True)
        col2.metric("False Positive", fp, border=True)
        col3.metric("False Negative", fn, border=True)
        col4.metric("True Positive", tp, border=True)

    # ======================================
    # TAB 3 - EXPERIMENT DETAILS
    # ======================================

    with tab3:

        st.subheader("Calibration Set")

        st.caption(
            "Optimasi bobot dan threshold pada "
            "30 pasangan judul."
        )

        st.dataframe(
            calibration_results.round(4),
            hide_index=True,
            width="stretch"
        )

        st.subheader("Held-Out Test Set")

        st.caption(
            "Evaluasi akhir menggunakan 30 pasangan "
            "setelah parameter ditetapkan."
        )

        st.dataframe(
            test_results.round(4),
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Hasil Evaluasi",
            data=test_results.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="hasil_evaluasi_nlp.csv",
            mime="text/csv"
        )

    st.divider()

    with st.expander("Keterbatasan Evaluasi"):

        st.markdown(
            """
            - Dataset evaluasi terdiri dari 60 pasangan.
            - Sebanyak 56 pasangan menggunakan judul
              hipotetis buatan AI.
            - Label hipotetis telah ditinjau dan
              disetujui pengguna.
            - Hasil evaluasi belum mewakili seluruh
              judul tugas akhir di dunia nyata.
            """
        )

def show_about():

    st.title("Tentang Project")

    st.subheader(
        "NLP Agent untuk Verifikasi Kemiripan "
        "Judul Tugas Akhir Menggunakan IndoBERT"
    )

    st.write(
        "Project UAS Natural Language Processing yang "
        "dikembangkan untuk membantu pemeriksaan awal "
        "kemiripan judul tugas akhir berdasarkan topik, "
        "objek, dan tujuan penelitian."
    )

    st.divider()

    st.subheader("Tujuan Pengembangan")

    st.markdown(
        """
        - Membantu pengguna menemukan judul penelitian
          yang memiliki kemiripan.
        - Mengurangi pengaruh kesamaan algoritma terhadap
          pengukuran kemiripan substantif.
        - Membandingkan pendekatan Full Title,
          Research Focus, dan Hybrid Similarity.
        - Menyediakan sistem pemeriksaan awal yang
          dapat digunakan secara interaktif.
        """
    )

    st.subheader("Teknologi yang Digunakan")

    technology = pd.DataFrame({
        "Komponen": [
            "Model NLP",
            "Framework",
            "Tokenization",
            "Text Representation",
            "Pooling",
            "Similarity",
            "Evaluation",
            "Application"
        ],
        "Teknologi": [
            "IndoBERT Base P1",
            "PyTorch",
            "Hugging Face Transformers",
            "Full Title dan Research Focus",
            "Masked Mean Pooling",
            "Cosine Similarity",
            "Scikit-learn",
            "Streamlit"
        ]
    })

    st.dataframe(
        technology,
        hide_index=True
    )

    st.subheader("Metodologi")

    st.markdown(
        """
        1. Normalisasi judul penelitian.
        2. Research Focus Extraction berbasis aturan.
        3. Tokenisasi menggunakan IndoBERT.
        4. Ekstraksi last hidden state.
        5. Masked Mean Pooling.
        6. Perhitungan Cosine Similarity.
        7. Ranking dan klasifikasi berdasarkan threshold.
        """
    )

    st.subheader("Hybrid Similarity")

    st.latex(
        r"S_{hybrid} = \alpha S_{full}"
        r" + (1-\alpha)S_{focus}"
    )

    st.write(
        "Bobot Hybrid Similarity dan threshold "
        "ditentukan menggunakan calibration set "
        "melalui proses grid search."
    )

    st.subheader("Dataset Penelitian")

    col1, col2, col3 = st.columns(3)

    col1.metric("Judul Referensi", 100)
    col2.metric("Calibration Pairs", 30)
    col3.metric("Test Pairs", 30)

    st.caption(
        "Database pencarian menggunakan 100 judul asli. "
        "Dataset evaluasi menggunakan kombinasi pasangan "
        "judul asli dan hipotetis."
    )

    st.subheader("Keterbatasan Sistem")

    st.markdown(
        """
        - IndoBERT digunakan tanpa fine-tuning.
        - Research Focus Extraction menggunakan aturan
          yang belum mencakup seluruh struktur judul.
        - Dataset evaluasi relatif kecil dan didominasi
          pasangan dengan judul hipotetis buatan AI.
        - Threshold klasifikasi pasangan belum
          tervalidasi secara menyeluruh untuk retrieval
          terhadap seluruh database.
        - Sistem tidak menentukan plagiarisme atau
          kelayakan judul secara mutlak.
        """
    )

    st.info(
        "Aplikasi berfungsi sebagai sistem pendukung "
        "pemeriksaan awal judul penelitian, bukan "
        "pengganti penilaian dosen pembimbing."
    )

# ==========================================
# APPLICATION NAVIGATION
# ==========================================

nav_pages = [
    st.Page(
        show_dashboard,
        title="Dashboard",
        icon=":material/dashboard:",
        default=True
    ),

    st.Page(
        show_verification,
        title="Verifikasi Judul",
        icon=":material/search:",
        url_path="verifikasi"
    ),

    st.Page(
        show_comparison,
        title="Perbandingan Judul",
        icon=":material/compare_arrows:",
        url_path="perbandingan"
    ),

    st.Page(
        show_evaluation,
        title="Evaluasi Model",
        icon=":material/bar_chart:",
        url_path="evaluasi"
    ),

    st.Page(
        show_about,
        title="Tentang Project",
        icon=":material/info:",
        url_path="tentang"
    )
]

current_page = st.navigation(
    nav_pages,
    position="hidden"
)

with st.sidebar:

    st.markdown("### NLP Title Verification")

    st.caption("IndoBERT Research Focus")

    st.divider()

    for nav_page in nav_pages:

        st.page_link(
            nav_page,
            width="stretch"
        )

    st.divider()

    st.caption("IndoBERT Base P1")

    st.caption(
        "UAS Natural Language Processing"
    )

current_page.run()