import re
from collections import Counter

PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

SPECIAL_TOKENS = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3


def tokenize(text):
    text = text.lower().strip()
    text = re.sub(r"([.!?,;:()])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


def build_vocab(sentences, min_freq=1):
    counter = Counter()

    for sentence in sentences:
        counter.update(tokenize(sentence))

    vocab = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}

    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def numericalize(sentence, vocab):
    tokens = tokenize(sentence)

    ids = [SOS_IDX]
    ids += [vocab.get(token, UNK_IDX) for token in tokens]
    ids += [EOS_IDX]

    return ids


def ids_to_sentence(ids, idx_to_token):
    tokens = []

    for idx in ids:
        token = idx_to_token.get(int(idx), UNK_TOKEN)

        if token in [SOS_TOKEN, PAD_TOKEN]:
            continue

        if token == EOS_TOKEN:
            break

        tokens.append(token)

    return " ".join(tokens)