from config import *
from src.dataset import load_parallel_data
from src.tokenizer import build_vocab
from src.utils import create_dirs, save_vocab

create_dirs()

pairs = load_parallel_data(
    EN_FILE,
    DE_FILE,
    max_sentences=MAX_SENTENCES,
    max_len=MAX_LEN
)

en_sentences = [pair[0] for pair in pairs]
de_sentences = [pair[1] for pair in pairs]

src_vocab = build_vocab(en_sentences)
tgt_vocab = build_vocab(de_sentences)

save_vocab(src_vocab, "checkpoints/src_vocab.pkl")
save_vocab(tgt_vocab, "checkpoints/tgt_vocab.pkl")

print("Vocabulary files saved.")
print(f"English vocab size: {len(src_vocab)}")
print(f"German vocab size: {len(tgt_vocab)}")