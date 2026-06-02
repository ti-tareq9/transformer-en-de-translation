import torch
from pathlib import Path

print("Model checkpoint exists:",
      Path("checkpoints/best_transformer.pt").exists())

print("Source vocabulary exists:",
      Path("checkpoints/src_vocab.pkl").exists())

print("Target vocabulary exists:",
      Path("checkpoints/tgt_vocab.pkl").exists())