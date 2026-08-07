import os

import numpy as np
import torch

from src.model_gru import GRUModel
from src.tokenizer import MidiTokenizer, TokenConfig


# ---------------------------------------------------------------------------
# Settings you will actually want to change
# ---------------------------------------------------------------------------

# MIDI exported from Ableton (right-click the clip -> Export MIDI Clip...)
SEED_MIDI_PATH = "data/my_clip.mid"

# How many tokens of your clip to feed the model as context.
# More context = the model "hears" more of your part, but is slower.
SEED_CONTEXT_TOKENS = 256

# How much new material to generate.
NUM_NEW_TOKENS = 512

# Lower = safer/more repetitive, higher = wilder. 0.8-1.0 is a sane range.
TEMPERATURE = 0.9

# Tempo of your Ableton project. Written into the output file so the clip
# lands at the right length when you drag it back in.
PROJECT_BPM = 120.0

# If True, the output contains only the newly generated material.
# If False, your seed is prepended so you can hear the transition.
NEW_MATERIAL_ONLY = True

OUT_PATH = "data/generated.mid"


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


def load_seed_tokens(tokenizer: MidiTokenizer) -> np.ndarray:
    """
    Tokenize your own recording and keep the tail as the model's prompt.

    We take the END of the clip, not the beginning: the model continues
    from wherever the context stops, so the last bars are what matters.
    """
    if not os.path.exists(SEED_MIDI_PATH):
        raise FileNotFoundError(
            f"No seed MIDI at {SEED_MIDI_PATH}.\n"
            "In Ableton: right-click your MIDI clip -> Export MIDI Clip... "
            f"and save it there."
        )

    tokens = tokenizer.midi_to_tokens(SEED_MIDI_PATH)

    if len(tokens) == 0:
        raise ValueError(
            f"{SEED_MIDI_PATH} tokenized to nothing. "
            "Is the clip empty, or is it a drum track? "
            "The tokenizer skips drum instruments."
        )

    return np.array(tokens[-SEED_CONTEXT_TOKENS:], dtype=np.int32)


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

    # Seed from your own recording instead of the training set
    seed_tokens = load_seed_tokens(tokenizer)
    print(f"seed: {SEED_MIDI_PATH}, {len(seed_tokens)} tokens")

    generated = generate_tokens(
        model=model,
        seed_tokens=seed_tokens,
        num_new_tokens=NUM_NEW_TOKENS,
        device=device,
        temperature=TEMPERATURE
    )

    print("generated length:", len(generated))

    if NEW_MATERIAL_ONLY:
        output_tokens = generated[len(seed_tokens):]
    else:
        output_tokens = generated

    # Convert tokens back to MIDI at the project tempo
    pm = tokenizer.tokens_to_pretty_midi(
        output_tokens,
        program=0,
        initial_tempo=PROJECT_BPM
    )

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pm.write(OUT_PATH)

    note_count = sum(len(inst.notes) for inst in pm.instruments)
    print(f"saved: {OUT_PATH} ({note_count} notes, {pm.get_end_time():.1f}s)")


if __name__ == "__main__":
    main()