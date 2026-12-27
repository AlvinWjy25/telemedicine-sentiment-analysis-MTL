import sys, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
)
from safetensors.torch import load_file
from sklearn.metrics import classification_report

ROOT_DIR = Path(__file__).resolve().parents[1]
print(f"ROOT_DIR: {ROOT_DIR}\n")

sys.path.append(str(ROOT_DIR))

from config.config_script import (
    INDOBERT_SPLIT_DATA_DIR,
    MODEL_NAME,
    LABEL2ID,
    WEIGHT_MAP_BERT,
    M1_DIR,
    TextPreprocessing
)
import torch.nn.functional as F

class MultiTaskSentimentDataset(Dataset):
    def __init__(
        self,
        texts,
        tokenizer,
        sentiment_labels=None,
        weight_labels=None,
        max_len=128,
    ):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_len,
        )
        self.sentiment_labels = (
            list(sentiment_labels) if sentiment_labels is not None else None
        )
        self.weight_labels = (
            list(weight_labels) if weight_labels is not None else None
        )

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(value[idx])
            for key, value in self.encodings.items()
        }
        if self.sentiment_labels is not None:
            item["labels"] = torch.tensor(
                self.sentiment_labels[idx],
                dtype=torch.long,
            )
        if self.weight_labels is not None:
            item["weight_labels"] = torch.tensor(
                self.weight_labels[idx],
                dtype=torch.long,
            )
        return item

class IndoBERTForMultiTask(nn.Module):
    def __init__(
        self,
        model_name = MODEL_NAME,
        num_sentiment_labels=3,
        num_weight_labels=3,
        aux_weight=0.5,
        dropout_rate=0.2,
        sentiment_class_weights=None,
        weight_class_weights=None,
    ):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(
            model_name,
            config=self.config,
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.sentiment_classifier = nn.Linear(
            self.config.hidden_size,
            num_sentiment_labels,
        )
        self.weight_classifier = nn.Linear(
            self.config.hidden_size,
            num_weight_labels,
        )
        self.aux_weight = aux_weight

        self.register_buffer(
            "sentiment_class_weights",
            sentiment_class_weights,
        )
        self.register_buffer(
            "weight_class_weights",
            weight_class_weights,
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        weight_labels=None,
        **kwargs,
    ):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        pooled_output = self.dropout(outputs.pooler_output)

        logits_sentiment = self.sentiment_classifier(pooled_output)
        logits_weight = self.weight_classifier(pooled_output)

        loss = None
        if labels is not None and weight_labels is not None:
            loss_sentiment = F.cross_entropy(
                logits_sentiment,
                labels,
                weight=self.sentiment_class_weights,
            )
            loss_weight = F.cross_entropy(
                logits_weight,
                weight_labels,
                weight=self.weight_class_weights,
            )
            loss = loss_sentiment + self.aux_weight * loss_weight

        return {
            "loss": loss,
            "logits": (logits_sentiment, logits_weight),
        }

class MTLInference(IndoBERTForMultiTask):
    def __init__(
            self, 
            model_name=MODEL_NAME, 
            model_path=None):
        
        super().__init__(
            model_name=model_name,
            sentiment_class_weights=torch.ones(3),
            weight_class_weights=torch.ones(3),
        )
        # super().__init__()

        self.is_setup = False
        self.model_path = model_path

    def setup(self):
        model_path = Path(self.model_path) if self.model_path else M1_DIR
        weights_path = model_path / "model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(
                f"Model weights tidak ditemukan: {weights_path}"
            )

        self.model_path = model_path
        print(f"Model yang dimuat: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.load_state_dict(
            load_file(
                str(weights_path),
                device="cpu",
            ),
            strict=True,
        )
        self.eval()

        self.is_setup = True
        return self

    def predict(self, df_req = None):

        if df_req is None:
            print(f"No dataframe for prediction is received, defaulting to 'test_inference.csv' for testing purpose.")
            input_path = Path(__file__).with_name("test_inference.csv")
            self.df_req = pd.read_csv(input_path)
        else:
            self.df_req = df_req.copy()
        self.df_req = self.df_req.reset_index(drop=True)

        preprocessor = TextPreprocessing(self.df_req, method="indobert")
        self.df_req = preprocessor.fit_inference(self.df_req)

        if self.is_setup is False:
            self.setup()

        if self.df_req.empty:
            raise ValueError("No reviews remain after preprocessing.")

        req_dataset = MultiTaskSentimentDataset(
            self.df_req["review_cleaned_normed"].fillna("").astype(str),
            self.tokenizer,
        )
        data_loader = DataLoader(
            req_dataset,
            batch_size=64,
            collate_fn=DataCollatorWithPadding(tokenizer=self.tokenizer),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device).eval()
        sentiment_probabilities = []
        weight_probabilities = []
        with torch.inference_mode():
            for batch in data_loader:
                batch = {
                    key: value.to(device)
                    for key, value in batch.items()
                }
                logits_sentiment, logits_weight = self(**batch)["logits"]
                sentiment_probabilities.append(
                    torch.softmax(logits_sentiment, dim=-1).cpu().numpy()
                )
                weight_probabilities.append(
                    torch.softmax(logits_weight, dim=-1).cpu().numpy()
                )

        sentiment_probabilities = np.concatenate(sentiment_probabilities)
        weight_probabilities = np.concatenate(weight_probabilities)

        predicted_sentiment = np.argmax(sentiment_probabilities, axis=-1)
        predicted_weight = np.argmax(weight_probabilities, axis=-1)

        id2sentiment = {
            value: key
            for key, value in LABEL2ID.items()
        }
        id2weight = {
            int(value): key
            for key, value in WEIGHT_MAP_BERT.items()
        }

        self.df_req["predicted_sentiment"] = [
            id2sentiment[int(index)]
            for index in predicted_sentiment
        ]
        self.df_req["predicted_weight"] = [
            id2weight[int(index)]
            for index in predicted_weight
        ]
        self.df_req["predicted_sentiment_probability"] = np.max(
            sentiment_probabilities,
            axis=-1,
        )
        self.df_req["predicted_weight_probability"] = np.max(
            weight_probabilities,
            axis=-1,
        )

        sentiment_probability_columns = []
        for label, label_id in LABEL2ID.items():
            column = f"probability_{label}"
            self.df_req[column] = sentiment_probabilities[:, label_id]
            sentiment_probability_columns.append(column)

        weight_probability_columns = []
        for label, label_id in WEIGHT_MAP_BERT.items():
            column = f"weight_probability_{label}"
            self.df_req[column] = weight_probabilities[:, int(label_id)]
            weight_probability_columns.append(column)

        result_columns = [
            column
            for column in (
                # "review",
                # "review_cleaned_normed",
                "predicted_sentiment",
                "predicted_sentiment_probability",
                *sentiment_probability_columns,
                "predicted_weight",
                "predicted_weight_probability",
                *weight_probability_columns,
            )
            if column in self.df_req.columns
        ]

        print(self.df_req[result_columns])
        return self.df_req[result_columns]

if __name__ == "__main__":
    MTLInference().setup().predict()