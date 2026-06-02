import torch

from config import *
from src.model import TransformerTranslator
from src.tokenizer import numericalize, ids_to_sentence, SOS_IDX, EOS_IDX
from src.utils import get_device, load_vocab


def translate_sentence(sentence, model, src_vocab, tgt_vocab, device, max_len=50):
    model.eval()

    idx_to_token = {idx: token for token, idx in tgt_vocab.items()}

    src_ids = numericalize(sentence, src_vocab)
    src_tensor = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0).to(device)

    generated = [SOS_IDX]

    with torch.no_grad():
        for _ in range(max_len):
            tgt_tensor = torch.tensor(generated, dtype=torch.long).unsqueeze(0).to(device)

            output = model(src_tensor, tgt_tensor)
            next_token = output[:, -1, :].argmax(dim=-1).item()

            generated.append(next_token)

            if next_token == EOS_IDX:
                break

    return ids_to_sentence(generated, idx_to_token)


def main():
    device = get_device()
    print(f"Using device: {device}")

    src_vocab = load_vocab("checkpoints/src_vocab.pkl")
    tgt_vocab = load_vocab("checkpoints/tgt_vocab.pkl")

    model = TransformerTranslator(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        dropout=DROPOUT,
        pad_idx=0
    ).to(device)

    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))

    while True:
        sentence = input("\nEnter English sentence or q to quit: ")

        if sentence.lower() == "q":
            break

        translation = translate_sentence(
            sentence,
            model,
            src_vocab,
            tgt_vocab,
            device
        )

        print("German:", translation)


if __name__ == "__main__":
    main()