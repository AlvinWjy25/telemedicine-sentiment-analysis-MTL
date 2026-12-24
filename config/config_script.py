from collections import Counter
from pathlib import Path
import re
import sys
import unicodedata
import warnings

import emoji
import ftfy
from nltk.corpus import stopwords
import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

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
M1_DIR = MODEL_DIR / 'M1' / 'best'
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


class TextPreprocessing:
    """Preprocess reviews, remove empty rows, and attach split IDs."""

    def __init__(self, df, split_file=None, method="tfidf", keep_stopwords:bool = True):
        ROOT_DIR = Path.cwd().resolve()
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))

        from config.config_script import (
            DEFAULT_NORM_DICT,
            PROTECTED_WORDS,
            SPLIT_FILE,
            PREPROCESSED_TFIDF_DATA_FILE,
            PREPROCESSED_INDOBERT_DATA_FILE,
            TFIDF_SPLIT_DATA_DIR,
            INDOBERT_SPLIT_DATA_DIR,
        )

        self.df = df.copy()
        self.method = method.lower()
        output_paths = {
            "tfidf": (PREPROCESSED_TFIDF_DATA_FILE, TFIDF_SPLIT_DATA_DIR),
            "indobert": (PREPROCESSED_INDOBERT_DATA_FILE, INDOBERT_SPLIT_DATA_DIR),
        }
        if self.method not in output_paths:
            raise ValueError(f"Unsupported preprocessing method: {method}")
        self.preprocessed_data_file, self.split_output_dir = output_paths[self.method]
        self.split_file = Path(split_file) if split_file is not None else SPLIT_FILE
        self._EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50]")
        self._warned_emoji = False
        self.dropped_empty_ids = []
        self.default_norm_dict = DEFAULT_NORM_DICT
        self.protected_words = PROTECTED_WORDS
        self.stop_counter = Counter()
        self.keep_stopwords = keep_stopwords

    def _fix_mojibake_step(self):
        self.df["review_cleaned"] = (
            self.df["review"].astype(str).apply(ftfy.fix_text)
        )

    def _convert_emoji_single(self, text: str) -> str:
        if not isinstance(text, str) or not self._EMOJI.search(text):
            return str(text)
        try:
            def _repl(chars, data):
                name = data.get("id") or data.get("en") or ""
                name = re.sub(
                    r"\b(light|medium|dark)?\s*(skin\s*tone|warna\s*kulit|kulit)\b",
                    "",
                    name,
                    flags=re.IGNORECASE,
                )
                name = name.strip(":").replace("_", " ").strip()
                if not name:
                    return " "
                return " emoji " + name + " "

            return emoji.replace_emoji(text, replace=_repl)
        except Exception:
            if not self._warned_emoji:
                warnings.warn(f"[ERROR] fail to convert emoji into text: {text}")
                self._warned_emoji = True
            return text

    def _convert_emoji(self):
        self.df["review_cleaned"] = self.df["review_cleaned"].apply(
            self._convert_emoji_single
        )

    def _clean(self):
        # Expand doctor and specialist titles before removing dots
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\bdr\.\s*", "dokter ", regex=True, case=False
        )
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\bsp\.\s*", "spesialis ", regex=True, case=False
        )

        # Expand reduplications (e.g., bisa2 -> bisa bisa, tiba² -> tiba tiba)
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\b([a-zA-Z]{2,})[-–]?[2²]\b", r"\1 \1", regex=True
        )

        # Normalize stylized unicode fonts (e.g., math bold/italic -> ascii)
        self.df["review_cleaned"] = self.df["review_cleaned"].apply(
            lambda x: unicodedata.normalize("NFKD", str(x))
        )

        # Keep ONLY standard lower a-z and whitespace
        self.df["review_cleaned"] = (
            self.df["review_cleaned"]
            .str.lower()
            .str.replace(
                r"\b(light|medium|dark)?\s*(skin\s*tone|warna\s*kulit|kulit)\b",
                "",
                regex=True,
            )
            .str.replace(r"[^a-z\s]", " ", regex=True)
            .str.replace(r"(.)\1{2,}", r"\1", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

    def _simple_clean(self): #khusus indobert
        """Minimal cleaning for IndoBERT: preserves punctuation (?, !, ., ,) & context."""
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\bdr\.\s*", "dokter ", regex=True, case=False
        )
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\bsp\.\s*", "spesialis ", regex=True, case=False
        )
        self.df["review_cleaned"] = self.df["review_cleaned"].str.replace(
            r"\b([a-zA-Z]{2,})[-–]?[2²]\b", r"\1 \1", regex=True
        )
        self.df["review_cleaned"] = self.df["review_cleaned"].apply(
            lambda x: unicodedata.normalize("NFKD", str(x))
        )
        self.df["review_cleaned"] = (
            self.df["review_cleaned"]
            .str.lower()
            .str.replace(r"http\S+|www\.\S+", " ", regex=True)  # hapus URL
            .str.replace(r"([?.!,])", r" \1 ", regex=True)      # beri spasi di sekitar tanda baca agar _norm_dict akurat
            .str.replace(r"[^a-z0-9\s?.!,]", " ", regex=True)   # pertahankan huruf, angka, dan tanda baca inti
            .str.replace(r"(.)\1{2,}", r"\1", regex=True)       # rapikan huruf berlebih (bagusss -> bagus)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
    
    def _norm_dict(self):
        self.df["review_cleaned_normed"] = self.df["review_cleaned"].apply(
            lambda text: " ".join(
                self.default_norm_dict.get(w, w) for w in text.split()
            )
        )

    def _load_stopwords_config(self):
        self.nltk_stops = set(stopwords.words("indonesian"))
        self.sastrawi_stops = set(StopWordRemoverFactory().get_stop_words())

        combined_stops = self.nltk_stops.union(self.sastrawi_stops)
        self.nltk_conflicts = self.protected_words.intersection(self.nltk_stops)
        self.sastrawi_conflicts = self.protected_words.intersection(self.sastrawi_stops)

        # Stopwords yang aman dihapus (mengecualikan PROTECTED_WORDS)
        self.safe_stops = combined_stops - self.protected_words

    def _remove_stopwords_safely(self):
        """Hapus stopwords dari kolom review_cleaned_normed untuk pipeline TF-IDF."""
        self._load_stopwords_config()
        all_removed = []

        def _filter_tokens(text):
            if not isinstance(text, str):
                return ""
            kept = []
            for w in text.split():
                if w in self.safe_stops:
                    all_removed.append(w)
                else:
                    kept.append(w)
            return " ".join(kept)

        self.df["review_cleaned_normed"] = self.df["review_cleaned_normed"].apply(
            _filter_tokens
        )
        self.stop_counter = Counter(all_removed)

    def _remove_empty_cleaned_rows(self):
        empty_mask = self.df["review_cleaned_normed"].str.strip() == ""
        self.dropped_empty_ids = self.df.loc[empty_mask, "orig_id"].tolist()

        if len(self.dropped_empty_ids) > 0:
            print(
                f"Empty reviews removed: {len(self.dropped_empty_ids)} "
                f"(orig_ids: {self.dropped_empty_ids})"
            )
            self.df = self.df[~empty_mask].copy()

    def _merge_frozen_split(self):
        split_cols = [c for c in self.df.columns if c.startswith("split")]
        self.df = self.df.drop(columns=split_cols, errors="ignore")

        splits = pd.read_csv(self.split_file)
        n_before = len(self.df)
        self.df = self.df.merge(
            splits, on="orig_id", how="inner", validate="one_to_one"
        )
        print(
            f"Rows before merge: {n_before:,}, after: {len(self.df):,} "
            f"(removed {n_before - len(self.df):,} not in split file)"
        )
        assert self.df["split"].notna().all()

    def _organize_column(self):
        if "group_key" not in self.df.columns:
            self.df["group_key"] = (
                self.df["review"]
                .astype(str)
                .str.lower()
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )

        self.df = self.df[[
            "orig_id",
            "group_key",
            "app_name",
            "rating",
            "sentiment",
            "weight",
            "review",
            "review_cleaned",
            "review_cleaned_normed",
            "split",
        ]]

    def _save_csv_outputs(self):
        self.preprocessed_data_file.parent.mkdir(parents=True, exist_ok=True)
        self.split_output_dir.mkdir(parents=True, exist_ok=True)

        self.df.to_csv(self.preprocessed_data_file, index=False)
        print(f"Preprocessed CSV saved to: {self.preprocessed_data_file}")

        for split_name, split_df in (
            ("train", self.train_df),
            ("val", self.val_df),
            ("test", self.test_df),
        ):
            output_file = self.split_output_dir / f"{split_name}.csv"
            split_df.to_csv(output_file, index=False)
            print(f"{split_name} CSV saved to: {output_file}")

    def fit_transform(self, df=None):
        if df is not None:
            self.df = df.copy()

        if "orig_id" not in self.df.columns:
            self.df["orig_id"] = self.df.index

        self.df = self.df.dropna(subset=["review"]).copy()
        self._fix_mojibake_step()
        self._convert_emoji()

        if self.method == "tfidf":
            self._clean()
        else:
            self._simple_clean()


        self._norm_dict()

        # Stopwords hanya dihapus jika method == 'tfidf'
        if self.method == "tfidf":
            if not self.keep_stopwords == True:
                self._remove_stopwords_safely()
            else: pass

        self._remove_empty_cleaned_rows()
        self._merge_frozen_split()
        self._organize_column()

        self.train_df = self.df[self.df["split"] == "train"].copy()
        self.val_df = self.df[self.df["split"] == "val"].copy()
        self.test_df = self.df[self.df["split"] == "test"].copy()

        self._save_csv_outputs()

        return self.df, self.train_df, self.val_df, self.test_df

    def fit_inference(self, df):

        self.df = df.dropna(subset=["review"]).copy()
        if "orig_id" not in self.df.columns:
            self.df["orig_id"] = self.df.index
        self._fix_mojibake_step()
        self._convert_emoji()
        
        if self.method == "tfidf":
            self._clean()
        else:
            self._simple_clean()
        
        self._norm_dict()
        self._remove_empty_cleaned_rows()

        return self.df