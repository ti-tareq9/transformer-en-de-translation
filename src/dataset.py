import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.tokenizer import numericalize, PAD_IDX


def load_parallel_data(en_path, de_path, max_sentences=50000, max_len=50):
    pairs = []

    if not os.path.exists(en_path) or not os.path.exists(de_path):
        raise FileNotFoundError(
            "Dataset files not found. Please put the English and German files inside the data/ folder."
        )

    with open(en_path, "r", encoding="utf-8") as f_en, open(de_path, "r", encoding="utf-8") as f_de:
        for en_line, de_line in zip(f_en, f_de):
            en_line = en_line.strip()
            de_line = de_line.strip()

            if len(en_line) == 0 or len(de_line) == 0:
                continue

            if len(en_line.split()) <= max_len and len(de_line.split()) <= max_len:
                pairs.append((en_line, de_line))

            if len(pairs) >= max_sentences:
                break

    return pairs


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_sentence, tgt_sentence = self.pairs[idx]

        src_ids = numericalize(src_sentence, self.src_vocab)
        tgt_ids = numericalize(tgt_sentence, self.tgt_vocab)

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
        )


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)

    src_batch = nn.utils.rnn.pad_sequence(
        src_batch,
        padding_value=PAD_IDX,
        batch_first=True
    )

    tgt_batch = nn.utils.rnn.pad_sequence(
        tgt_batch,
        padding_value=PAD_IDX,
        batch_first=True
    )

    return src_batch, tgt_batch