from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

# Data
RAW_DATA_DIR = ROOT_DIR / "data" / "raw" / "WeightedSentimentTelemedicineDataset.csv"
SPLIT_FILE = ROOT_DIR / "data" / "splits" / "split_ids.csv"

PREPROCESSED_DIR = ROOT_DIR / "data" / "preprocessed"
PREPROCESSED_TFIDF_DATA_FILE = PREPROCESSED_DIR / "Weighted_Sentiment_TFIDF.csv"
PREPROCESSED_INDOBERT_DATA_FILE = PREPROCESSED_DIR / "Weighted_Sentiment_IndoBERT.csv"
TFIDF_SPLIT_DATA_DIR = PREPROCESSED_DIR / "split" / "tfidf"
INDOBERT_SPLIT_DATA_DIR = PREPROCESSED_DIR / "split" / "indobert"

# Artifacts
ARTIFACT_DIR = ROOT_DIR / "artifact"
MODEL_DIR = ARTIFACT_DIR / "model"
B1_DIR = MODEL_DIR / "B1"
TUNING_DIR = ARTIFACT_DIR / "tuning"
PRED_DIR = ARTIFACT_DIR / "predictions"
for _d in (B1_DIR, TUNING_DIR, PRED_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Model and labels
MODEL_NAME = "indobenchmark/indobert-base-p1"
LABEL2ID = {"NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2}
WEIGHT_MAP_BERT = {"UNINFORMATIVE": 0.0, "INFORMATIVE": 1.0, "COMPLEX": 2.0}

# Sentiment-bearing words kept out of the stopword list
PROTECTED_WORDS = {
    # Negations and contrasts
    'tidak', 'tak', 'bukan', 'belum', 'jangan', 'kurang', 'tanpa',
    'tapi', 'tetapi', 'namun', 'padahal',
    # Intensifiers and degree
    'sangat', 'sekali', 'lebih', 'paling', 'terlalu', 'banyak', 'cukup',
    # Modals and functional context
    'bisa', 'cuma', 'malah',
    # Sentiment words listed as stopwords
    'baik', 'bagus', 'benar', 'jelas', 'tepat', 'puas', 'suka',
    'lama', 'cepat',
}

DEFAULT_NORM_DICT = {
    # Negation
    'gk': 'tidak', 'ga': 'tidak', 'gak': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak',
    'engga': 'tidak', 'enggak': 'tidak', 'tdk': 'tidak', 'tak': 'tidak', 'tdak': 'tidak',
    'gabisa': 'tidak bisa', 'gaada': 'tidak ada', 'gaje': 'tidak jelas',
    # Medical and app terms
    'apk': 'aplikasi', 'app': 'aplikasi', 'rs': 'rumah sakit', 'konsul': 'konsultasi',
    'fast': 'cepat', 'aktf': 'aktif',
    # Prepositions and conjunctions
    'd': 'di', 'yg': 'yang', 'dg': 'dengan', 'dgn': 'dengan', 'utk': 'untuk',
    'tp': 'tapi', 'jg': 'juga', 'trs': 'terus', 'dr': 'dari', 'dri': 'dari', 'sm': 'sama',
    'klo': 'kalau', 'klau': 'kalau', 'kalo': 'kalau', 'krn': 'karena', 'karna': 'karena',
    'jk': 'jika', 'pdhl': 'padahal',
    # Adverbs, time and quantity
    'sdh': 'sudah', 'udh': 'sudah', 'udah': 'sudah', 'blm': 'belum',
    'aja': 'saja', 'bgt': 'banget', 'bgs': 'bagus', 'dpt': 'dapat',
    'smpe': 'sampai', 'sampe': 'sampai', 'org': 'orang', 'bs': 'bisa',
    'jd': 'jadi', 'kpn': 'kapan', 'knp': 'kenapa', 'thn': 'tahun',
    'bnyk': 'banyak', 'gmn': 'bagaimana', 'gimana': 'bagaimana',
    'pake': 'pakai', 'pk': 'pakai', 'hrs': 'harus', 'lg': 'lagi',
    'lgi': 'lagi', 'bkn': 'bukan', 'cm': 'cuma', 'cuman': 'cuma',
    'dlu': 'dulu', 'tdi': 'tadi', 'ky': 'kayak',
    # Communication and particles
    'sy': 'saya', 'tlng': 'tolong', 'tlg': 'tolong',
    'lbih': 'lebih', 'lbh': 'lebih', 'jwbany': 'jawabannya', 'jwb': 'jawab',
    'krja': 'kerja', 'yaudh': 'ya sudah', 'si': 'sih', 'ko': 'kok',
    # Gratitude and satisfaction
    'makasih': 'terima kasih', 'trims': 'terima kasih', 'tks': 'terima kasih',
    'thx': 'terima kasih', 'ty': 'terima kasih', 'trimakasih': 'terima kasih',
    'terimakasih': 'terima kasih', 'mantul': 'mantap betul', 'goodjob': 'good job',
    # Elongated and colloquial variants
    'baiik': 'baik', 'siip': 'sip', 'sipp': 'sip',
    'ok': 'oke', 'okee': 'oke', 'okey': 'oke', 'okeyy': 'oke', 'okeh': 'oke',
    'sanga': 'sangat',
}