import os
import glob
import numpy as np
from tqdm import tqdm
from src.tokenizer import MidiTokenizer, TokenConfig


def main():
    midi_dir = "data/midi_raw"
    out_path = "data/dataset.npz"
    os.makedirs("data", exist_ok=True)

    paths = sorted(glob.glob(os.path.join(midi_dir, "*.mid"))) + \
            sorted(glob.glob(os.path.join(midi_dir, "*.midi")))

    if not paths:
        raise RuntimeError(f"No MIDI files found in {midi_dir}")

    cfg = TokenConfig(dt=0.02, max_shift=100)
    tokenizer = MidiTokenizer(cfg)

    sequences = []
    for p in tqdm(paths, desc="Tokenizing"):
        token_seq = tokenizer.midi_to_tokens(p)
        if len(token_seq) >= 200:
            sequences.append(token_seq)

    if len(sequences) < 5:
        print("Warning: very few usable MIDI files found.")

    rng = np.random.default_rng(42)
    rng.shuffle(sequences)

    split = int(0.9 * len(sequences))
    train = sequences[:split]
    val = sequences[split:]

    np.savez_compressed(
        out_path,
        train=np.array(train, dtype=object),
        val=np.array(val, dtype=object),
        vocab_size=cfg.vocab_size
    )

    print(f"Saved {out_path}: train={len(train)} val={len(val)} vocab={cfg.vocab_size}")


if __name__ == "__main__":
    main()