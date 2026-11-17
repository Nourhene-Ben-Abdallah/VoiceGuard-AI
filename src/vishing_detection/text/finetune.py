"""Fine-tuning XLM-R base sur les transcriptions (notebook 02)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def finetune_xlmr(train_texts, train_labels, val_texts, val_labels, out_dir: str | Path, *, model_name: str = "xlm-roberta-base",
                  epochs: int = 4, lr: float = 2e-5, batch_size: int = 16, max_len: int = 256, seed: int = 42,
                  work_dir: str | Path = "runs/xlmr") -> Path:
    """Entraîne, garde le meilleur point de contrôle (AUC de validation) et sauvegarde modèle + tokenizer dans out_dir."""
    import torch
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)

    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)

    class DS(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.enc, self.labels = tok(list(texts), truncation=True, max_length=max_len), list(map(int, labels))

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = self.labels[i]
            return item

    def metrics(ep):
        lg, lb = ep
        p = torch.softmax(torch.tensor(lg), dim=-1)[:, 1].numpy()
        return {"accuracy": accuracy_score(lb, p >= .5), "f1": f1_score(lb, p >= .5), "roc_auc": roc_auc_score(lb, p)}

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    steps_per_epoch = int(np.ceil(len(train_labels) / batch_size))
    args = TrainingArguments(output_dir=str(work_dir), per_device_train_batch_size=batch_size, per_device_eval_batch_size=32,
                             learning_rate=lr, num_train_epochs=epochs, weight_decay=0.01,
                             warmup_steps=int(0.1 * steps_per_epoch * epochs), eval_strategy="epoch", save_strategy="epoch",
                             load_best_model_at_end=True, metric_for_best_model="roc_auc", save_total_limit=1,
                             fp16=torch.cuda.is_available(), report_to="none", seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=DS(train_texts, train_labels), eval_dataset=DS(val_texts, val_labels),
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return out_dir
