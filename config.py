SEED = 42

EN_FILE = "data/news-commentary-v9.de-en.en"
DE_FILE = "data/news-commentary-v9.de-en.de"

MAX_SENTENCES = 50000
MAX_LEN = 50
BATCH_SIZE = 16

D_MODEL = 256
NHEAD = 4
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
DIM_FEEDFORWARD = 1024
DROPOUT = 0.1

LR = 0.0001
EPOCHS = 10

CHECKPOINT_PATH = "checkpoints/best_transformer.pt"