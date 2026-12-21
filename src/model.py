import tempfile

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from scipy.special import expit
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

from .data import TECHNIQUES

BASE_MODEL = "BAAI/bge-m3"
MAX_LENGTH = 2048
EFFECTIVE_BATCH = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AsymmetricLoss(nn.Module):
    """ASL (Ridnik et al., 2021) with the authors' hyperparameters."""

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_pos = probs
        probs_neg = 1 - probs
        if self.clip > 0:
            probs_neg = (probs_neg + self.clip).clamp(max=1)
        loss_pos = targets * torch.log(probs_pos.clamp(min=self.eps)) * (1 - probs_pos) ** self.gamma_pos
        loss_neg = (1 - targets) * torch.log(probs_neg.clamp(min=self.eps)) * (1 - probs_neg) ** self.gamma_neg
        return -(loss_pos + loss_neg).mean()


def load_encoder(path):
    """BGE-M3 with an XLM-RoBERTa classification head on <s>, one output per technique."""
    return AutoModelForSequenceClassification.from_pretrained(
        str(path), attn_implementation="sdpa", problem_type="multi_label_classification",
        num_labels=len(TECHNIQUES), id2label=dict(enumerate(TECHNIQUES)),
        label2id={t: i for i, t in enumerate(TECHNIQUES)})


class EncoderTrainer(Trainer):
    """One encoder trained with ASL ("asl") or with standard binary cross-entropy ("bce")."""

    def __init__(self, *args, loss="asl", **kwargs):
        super().__init__(*args, **kwargs)
        self.loss = loss

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        logits = outputs.get("logits").float()
        if self.loss == "asl":
            loss = AsymmetricLoss()(logits, labels.float())
        else:
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return (loss, outputs) if return_outputs else loss


class HybridModel(nn.Module):
    """One encoder reads the text and the other the justifications; the decision averages their logits."""

    def __init__(self, text_path, justification_path=None):
        super().__init__()
        self.text_branch = load_encoder(text_path)
        self.justification_branch = load_encoder(justification_path or text_path)
        self.config = self.text_branch.config

    def gradient_checkpointing_enable(self, **kwargs):
        self.text_branch.gradient_checkpointing_enable(**kwargs)
        self.justification_branch.gradient_checkpointing_enable(**kwargs)

    def forward(self, text_ids, text_mask, just_ids, just_mask, **kwargs):
        text_logits = self.text_branch(input_ids=text_ids, attention_mask=text_mask).logits
        just_logits = self.justification_branch(input_ids=just_ids, attention_mask=just_mask).logits
        return {"logits": (text_logits + just_logits) / 2, "text_logits": text_logits, "just_logits": just_logits}

    def save(self, path):
        self.text_branch.save_pretrained(str(path / "text"))
        self.justification_branch.save_pretrained(str(path / "justifications"))

    @classmethod
    def from_saved(cls, path):
        return cls(path / "text", path / "justifications")


class HybridTrainer(Trainer):
    """Loss: ASL of the averaged logits plus the ASL of each branch."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels").float()
        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
        asl = AsymmetricLoss()
        loss = asl(outputs["logits"].float(), labels)
        loss = loss + (asl(outputs["text_logits"].float(), labels) + asl(outputs["just_logits"].float(), labels))
        return (loss, outputs) if return_outputs else loss


def pad(sequences, value, device=None):
    length = max(len(s) for s in sequences)
    return torch.tensor([list(s) + [value] * (length - len(s)) for s in sequences], dtype=torch.long, device=device)


class HybridCollator:
    """Pads each branch to its longest sequence in the batch."""

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, examples):
        return {"text_ids": pad([e["text_ids"] for e in examples], self.pad_id),
                "text_mask": pad([e["text_mask"] for e in examples], 0),
                "just_ids": pad([e["just_ids"] for e in examples], self.pad_id),
                "just_mask": pad([e["just_mask"] for e in examples], 0),
                "labels": torch.tensor([e["labels"] for e in examples], dtype=torch.float)}


def encoder_dataset(texts, labels, tokenizer):
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
    ds = Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                            "labels": np.asarray(labels, dtype=float).tolist()})
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return ds


def hybrid_dataset(texts, justifications, labels, tokenizer):
    a = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
    b = tokenizer(list(justifications), truncation=True, max_length=MAX_LENGTH)
    return Dataset.from_dict({"text_ids": a["input_ids"], "text_mask": a["attention_mask"],
                              "just_ids": b["input_ids"], "just_mask": b["attention_mask"],
                              "labels": np.asarray(labels, dtype=float).tolist()})


def default_batch_size():
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    return 16 if gpu_gb >= 70 else 8 if gpu_gb >= 35 else 4


def training_args(seed, batch_size=None):
    batch_size = batch_size or default_batch_size()
    bf16 = torch.cuda.is_bf16_supported()
    return TrainingArguments(
        output_dir=tempfile.mkdtemp(), eval_strategy="no", save_strategy="no",
        learning_rate=1e-5, num_train_epochs=5, weight_decay=0.01,
        warmup_steps=0.06,  # in transformers 5, a value below 1 is a fraction of the training steps
        per_device_train_batch_size=batch_size, gradient_accumulation_steps=EFFECTIVE_BATCH // batch_size,
        bf16=bf16, fp16=not bf16, gradient_checkpointing=True, seed=seed,
        logging_steps=50, report_to="none", remove_unused_columns=False, label_names=["labels"])


def autocast():
    # mixed precision only on the GPU, as in the paper runs; on the CPU it is much slower
    on_gpu = DEVICE.type == "cuda"
    dtype = torch.bfloat16 if on_gpu and torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast(device_type=DEVICE.type, dtype=dtype, enabled=on_gpu)


@torch.no_grad()
def predict_encoder(model, tokenizer, texts, batch_size=16):
    """Probabilities in the order of the inputs."""
    model.eval()
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
    order = np.argsort([len(x) for x in enc["input_ids"]], kind="stable")  # sorting by length reduces padding
    logits = np.zeros((len(order), len(TECHNIQUES)), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        with autocast():
            out = model(input_ids=pad([enc["input_ids"][i] for i in idx], tokenizer.pad_token_id, DEVICE),
                        attention_mask=pad([enc["attention_mask"][i] for i in idx], 0, DEVICE))
        logits[idx] = out.logits.float().cpu().numpy()
    return expit(logits)


@torch.no_grad()
def predict_hybrid(model, tokenizer, texts, justifications, batch_size=16):
    """Probabilities of the averaged logits, in the order of the inputs."""
    model.eval()
    a = tokenizer(list(texts), truncation=True, max_length=MAX_LENGTH)
    b = tokenizer(list(justifications), truncation=True, max_length=MAX_LENGTH)
    lengths = np.array([len(x) for x in a["input_ids"]]) + np.array([len(x) for x in b["input_ids"]])
    order = np.argsort(lengths, kind="stable")  # sorting by length reduces padding
    logits = np.zeros((len(order), len(TECHNIQUES)), dtype=np.float32)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        with autocast():
            out = model(text_ids=pad([a["input_ids"][i] for i in idx], tokenizer.pad_token_id, DEVICE),
                        text_mask=pad([a["attention_mask"][i] for i in idx], 0, DEVICE),
                        just_ids=pad([b["input_ids"][i] for i in idx], tokenizer.pad_token_id, DEVICE),
                        just_mask=pad([b["attention_mask"][i] for i in idx], 0, DEVICE))
        logits[idx] = out["logits"].float().cpu().numpy()
    return expit(logits)
