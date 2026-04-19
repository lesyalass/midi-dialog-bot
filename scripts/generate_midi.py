import numpy as np
import torch

from src.model_gru import GRUModel
from src.tokenizer import MidiTokenizer, TokenConfig


def sample_next_token(logits: torch.Tensor, temperature: float = 1.0) -> int:
    """
    Sample one token from model logits.

    logits: shape (vocab_size,)
    temperature:
        - lower than 1.0 -> more conservative
        - higher than 1.0 -> more random
    """
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())


def generate_tokens(
    model: GRUModel,
    seed_tokens: np.ndarray,
    num_new_tokens: int,
    device: torch.device,
    temperature: float = 1.0
) -> np.ndarray:
    """
    Generate new tokens autoregressively.

    seed_tokens: initial context for the model
    num_new_tokens: how many new tokens to generate
    """
    model.eval()

    generated = list(seed_tokens.astype(int))
    h = None

    with torch.no_grad():
        # Feed the seed sequence token by token
        for token in generated[:-1]:
            x = torch.tensor([[token]], dtype=torch.long, device=device)
            _, h = model(x, h)

        current_token = generated[-1]

        # Generate one token at a time
        for _ in range(num_new_tokens):
            x = torch.tensor([[current_token]], dtype=torch.long, device=device)
            logits, h = model(x, h)

            # logits shape is (1, 1, vocab_size)
            next_logits = logits[0, 0]
            next_token = sample_next_token(next_logits, temperature=temperature)

            generated.append(next_token)
            current_token = next_token

    return np.array(generated, dtype=np.int32)


def main():
    cfg = TokenConfig(dt=0.02, max_shift=100)
    tokenizer = MidiTokenizer(cfg)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    # Load checkpoint
    checkpoint = torch.load("data/gru_best.pt", map_location=device)
    vocab_size = int(checkpoint["vocab_size"])

    model = GRUModel(vocab_size=vocab_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Load tokenized dataset
    data = np.load("data/dataset.npz", allow_pickle=True)
    train_seqs = data["train"]

    # Take one training sequence as a seed
    seed_seq = train_seqs[0]

    # Keep only a short prefix as the prompt
    prompt_length = min(128, len(seed_seq))
    seed_tokens = np.array(seed_seq[:prompt_length], dtype=np.int32)

    print("seed length:", len(seed_tokens))

    # Generate 512 new tokens
    generated = generate_tokens(
        model=model,
        seed_tokens=seed_tokens,
        num_new_tokens=512,
        device=device,
        temperature=0.9
    )

    print("generated length:", len(generated))

    # Convert tokens back to MIDI
    pm = tokenizer.tokens_to_pretty_midi(generated, program=0)

    # Save MIDI file
    out_path = "data/generated.mid"
    pm.write(out_path)

    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()