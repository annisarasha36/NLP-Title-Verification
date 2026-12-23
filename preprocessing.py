import re
import unicodedata
import pandas as pd

def normalize_title(text):
    if pd.isna(text):
        return ""

    text = str(text)

    # Normalisasi karakter Unicode
    text = unicodedata.normalize("NFC", text)

    # Merapikan spasi berlebih
    text = re.sub(r"\s+", " ", text)

    # Menghapus spasi di awal dan akhir
    text = text.strip()

    return text


METHOD_PATTERN = '(?:metode|algoritma|pendekatan|arsitektur|convolutional neural network|cnn|na[iï]ve bayes|random forest|support vector machine|svm|k-nearest neighbor|knn|long short.term memory|lstm|deep learning|machine learning|fuzzy logic|decision tree|bert|indobert|certainty factor|fast corner detection|yolo(?:v\\d+)?|you only look once|enhanced super-resolution gan|esrgan|(?:model\\s+)?jaringan (?:saraf|syaraf) tiruan|artificial neural network|ann|pencocokan string|string matching|pelacakan marker)'

def extract_research_focus(text):

    text = normalize_title(text)

    if not text:
        return ""

    # Pertahankan judul jika metode merupakan
    # bagian utama dari tujuan penelitian
    if re.match(
        r"^(perbandingan|evaluasi kinerja|analisis kinerja)\b",
        text,
        flags=re.IGNORECASE
    ):
        return text

    # Pola tambahan: nama metode langsung di awal judul
    direct_method_match = re.match(
        r"^(?:features from accelerated segment test\s*"
        r"\(fast\)|fast)\s+corner detection\s+"
        r"(?:pada|untuk|dalam)\s+(.+)$",
        text,
        flags=re.IGNORECASE
    )

    if direct_method_match:
        focus = direct_method_match.group(1).strip()

        if len(focus.split()) >= 3:
            return focus

    # Pola 1: metode berada di awal judul
    prefix_match = re.match(
        r"^(?:implementasi|penerapan|penggunaan)\s+"
        + METHOD_PATTERN +
        r"\b.*?\s+(?:pada|untuk|dalam)\s+(.+)$",
        text,
        flags=re.IGNORECASE
    )

    if prefix_match:
        focus = prefix_match.group(1).strip()

        if len(focus.split()) >= 3:
            return focus

    # Pola 2: metode berada di akhir judul
    suffix_match = re.search(
        r"\s+(?:menggunakan|dengan)\s+"
        + METHOD_PATTERN +
        r"\b.*$",
        text,
        flags=re.IGNORECASE
    )

    if suffix_match:

        method_part = suffix_match.group()

        # Hindari menghapus objek atau tujuan penelitian
        # yang mungkin masih berada setelah nama metode
        has_additional_context = re.search(
            r"\b(?:pada|untuk|dalam|terhadap|"
            r"berbasis|studi kasus)\b",
            method_part,
            flags=re.IGNORECASE
        )

        if not has_additional_context:
            focus = text[:suffix_match.start()].strip()

            if len(focus.split()) >= 3:
                return focus

    # Fallback: pertahankan judul lengkap
    return text
