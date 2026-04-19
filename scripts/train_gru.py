import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from src.model_gru import GRUModel


class SeqDataset(Dataset):
    def __init__(self, sequences, block_size: int = 1024):
        self.seqs = sequences
        self.block = block_size

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        s = self.seqs[idx]

        # If the sequence is short, use it as is
        # Otherwise, take a random chunk of length block_size + 1
        if len(s) <= self.block + 1:
            chunk = s
        else:
            start = np.random.randint(0, len(s) - self.block - 1)
            chunk = s[start:start + self.block + 1]

        # x is the input sequence
        # y is the same sequence shifted by one token
        x = chunk[:-1]
        y = chunk[1:]

        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def collate_batch(batch):
    """
    Pads variable-length sequences inside a batch.

    batch is a list of (x, y) pairs, where each x/y may have different length.
    We pad them to the same length so they can be stacked into a tensor.
    """
    xs, ys = zip(*batch)

    max_len = max(x.size(0) for x in xs)

    x_padded = torch.zeros(len(xs), max_len, dtype=torch.long)
    y_padded = torch.full((len(ys), max_len), fill_value=-100, dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        x_padded[i, :x.size(0)] = x
        y_padded[i, :y.size(0)] = y

    return x_padded, y_padded


def main():
    data = np.load("data/dataset.npz", allow_pickle=True)

    train_seqs = data["train"]
    val_seqs = data["val"]
    vocab_size = int(data["vocab_size"])

    # Use Apple Silicon GPU if available, otherwise CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    train_ds = SeqDataset(train_seqs, block_size=1024)
    val_ds = SeqDataset(val_seqs, block_size=1024)

    train_dl = DataLoader(
        train_ds,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch
    )

    model = GRUModel(vocab_size=vocab_size).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # ignore_index=-100 means padded targets do not contribute to loss
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_val = float("inf")

    for epoch in range(1, 11):
        # -------------------------
        # Training
        # -------------------------
        model.train()
        train_loss_sum = 0.0

        for x, y in tqdm(train_dl, desc=f"epoch {epoch} train"):
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)

            logits, _ = model(x)

            # logits: (B, T, V) -> (B*T, V)
            # y:      (B, T)    -> (B*T)
            loss = loss_fn(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            loss.backward()
            opt.step()

            train_loss_sum += loss.item()

        # -------------------------
        # Validation
        # -------------------------
        model.eval()
        val_loss_sum = 0.0

        with torch.no_grad():
            for x, y in tqdm(val_dl, desc=f"epoch {epoch} val"):
                x = x.to(device)
                y = y.to(device)

                logits, _ = model(x)

                loss = loss_fn(
                    logits.reshape(-1, vocab_size),
                    y.reshape(-1)
                )

                val_loss_sum += loss.item()

        train_loss = train_loss_sum / max(1, len(train_dl))
        val_loss = val_loss_sum / max(1, len(val_dl))

        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        # Save the best model checkpoint
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "vocab_size": vocab_size,
                },
                "data/gru_best.pt"
            )
            print("saved: data/gru_best.pt")


if __name__ == "__main__":
    main()