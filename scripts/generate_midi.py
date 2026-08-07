import os
from collections import Counter

import numpy as np
import torch

from src.model_gru import GRUModel
from src.tokenizer import MidiTokenizer, TokenConfig


# ---------------------------------------------------------------------------
# Input / output
# ---------------------------------------------------------------------------

# MIDI exported from Ableton (right-click the clip -> Export MIDI Clip...)
SEED_MIDI_PATH = "data/my_clip.mid"

OUT_PATH = "data/generated.mid"

# Tempo of your Ableton project. Written into the output file so the clip
# lands at the right length when you drag it back in.
PROJECT_BPM = 160.0


# ---------------------------------------------------------------------------
# How much to generate
# ---------------------------------------------------------------------------

# How many tokens of your clip to feed the model as context.
# Note: a short sparse clip is only ~150 tokens in total, so anything above
# that already means "the whole clip". Raising it further does nothing.
SEED_CONTEXT_TOKENS = 256

# How many tokens to generate. With SPARSITY turned up most tokens are silence,
# so you need noticeably more of them to get the same amount of music.
NUM_NEW_TOKENS = 1500

# Stop early once this much music exists, so a high SPARSITY cannot run away
# into minutes of silence. Set to 0 to always use the full token budget.
MAX_OUTPUT_SECONDS = 45.0


# ---------------------------------------------------------------------------
# Density controls - this is what stops the model from noodling
# ---------------------------------------------------------------------------

# Density is bracketed from both sides, which is far more predictable than one
# vague "sparsity" number:
#
#   MAX_GAP_SECONDS  - floor. Never go longer than this without a note, so the
#                      result cannot thin out into nothing.
#   MIN_ONSET_GAP    - ceiling, applied in cleanup below. Never busier than this.
#
# Together these pin the result between roughly 0.7 and 2 notes per second.
MAX_GAP_SECONDS = 1.5

# Nudge towards holding notes and leaving space, within those limits.
#   0.0 = raw model (dense, fast, classical-piano noodling)
#   1.5 = calmer, still moving
#   3.0 = sparse, long tones
SPARSITY = 1.5

# Sampling randomness. Lower = more predictable.
TEMPERATURE = 0.9

# Only sample from the K most likely tokens. Cuts out the weird outliers.
TOP_K = 20


# ---------------------------------------------------------------------------
# Post-processing - applied after generation, guarantees the result
# ---------------------------------------------------------------------------

# Minimum time between note starts - the density ceiling. Whatever the model
# does, the result cannot be busier than this. Set to 0 to disable.
MIN_ONSET_GAP = 0.5

# Any note shorter than this gets stretched to it. Set to 0 to disable.
MIN_NOTE_SECONDS = 0.8

# Drop the silence before the first note, so the clip starts where the music
# does instead of 20 seconds in.
TRIM_LEADING_SILENCE = True

# Drop notes so no more than this many sound at once. Set to 0 to disable.
MAX_POLYPHONY = 2

# Move generated notes into the same octave range as your clip, by octaves
# (so the melodic shape survives).
FOLD_TO_SEED_RANGE = True

# Snap generated pitches to the pitch classes you actually played, so the
# result stays in your key instead of wandering.
SNAP_TO_SEED_KEY = True

# Stretch the generated timeline. 1.0 = as generated, 2.0 = half speed.
TIME_STRETCH = 1.0

# If True, output only the newly generated material.
# If False, your seed is prepended so you can hear the transition.
NEW_MATERIAL_ONLY = True


# ---------------------------------------------------------------------------


def sample_next_token(
    logits: torch.Tensor,
    cfg: TokenConfig,
    temperature: float = 1.0,
    top_k: int = 0,
    sparsity: float = 0.0,
    force_note: bool = False,
) -> int:
    """
    Sample one token from model logits.

    sparsity shifts the balance between "play a note" and "wait":
    time-shift tokens get a bonus, note-on tokens get a penalty. Note-off
    tokens are left alone - penalising them would leave notes hanging.

    force_note bans waiting for this step, to break out of a silence loop.
    """
    logits = logits.clone()

    if force_note:
        logits[cfg.time_base:cfg.vocab_size] = float("-inf")

    # Top-k FIRST, on the model's own opinion.
    #
    # Doing it the other way round is a trap: the sparsity bonus is applied to
    # a hundred time-shift tokens at once, so they crowd out every note and
    # the model generates pure silence. Ask the model what is plausible, then
    # re-weight within that shortlist.
    if top_k and top_k > 0:
        values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)))
        filtered = torch.full_like(logits, float("-inf"))
        filtered[indices] = values
        logits = filtered

    if sparsity != 0.0:
        # A flat bonus, deliberately not scaled by wait length. Rewarding
        # longer waits more sounds like a good idea and is not: every gap
        # snaps to the maximum and the piece turns into two notes and a lot
        # of nothing.
        shift_slice = logits[cfg.time_base:cfg.vocab_size]
        shift_slice[torch.isfinite(shift_slice)] += sparsity

        on_slice = logits[cfg.note_on_base:cfg.note_on_base + 128]
        on_slice[torch.isfinite(on_slice)] -= sparsity * 0.5

    logits = logits / temperature

    probs = torch.softmax(logits, dim=-1)
    next_token = torch.multinomial(probs, num_samples=1)
    return int(next_token.item())


def generate_tokens(
    model: GRUModel,
    seed_tokens: np.ndarray,
    num_new_tokens: int,
    device: torch.device,
    cfg: TokenConfig,
    temperature: float = 1.0,
    top_k: int = 0,
    sparsity: float = 0.0,
    max_seconds: float = 0.0,
    max_gap_seconds: float = 0.0,
) -> np.ndarray:
    """
    Generate new tokens autoregressively.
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
        elapsed = 0.0
        gap = 0.0

        for _ in range(num_new_tokens):
            x = torch.tensor([[current_token]], dtype=torch.long, device=device)
            logits, h = model(x, h)

            # A run of waits pushes the hidden state further towards "rest",
            # which makes the next wait even more likely. Left alone the model
            # locks into silence, so we cap the gap in real seconds.
            force_note = max_gap_seconds > 0 and gap >= max_gap_seconds

            # logits shape is (1, 1, vocab_size)
            next_token = sample_next_token(
                logits[0, 0],
                cfg=cfg,
                temperature=temperature,
                top_k=top_k,
                sparsity=sparsity,
                force_note=force_note,
            )

            generated.append(next_token)
            current_token = next_token

            # Stop once we have enough music. With sparsity turned up most
            # tokens are silence, so the token budget alone is a poor measure.
            if cfg.time_base <= next_token < cfg.vocab_size:
                step = ((next_token - cfg.time_base) + 1) * cfg.dt
                elapsed += step
                gap += step
                if max_seconds > 0 and elapsed >= max_seconds:
                    break
            else:
                gap = 0.0

    return np.array(generated, dtype=np.int32)


def token_mix(tokens, cfg: TokenConfig):
    """Count what the model actually emitted. Useful when output is empty."""
    tokens = np.asarray(tokens)
    note_on = int(((tokens >= 0) & (tokens < 128)).sum())
    note_off = int(((tokens >= 128) & (tokens < 256)).sum())
    shift = int(((tokens >= cfg.time_base) & (tokens < cfg.vocab_size)).sum())
    return note_on, note_off, shift


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------


def load_seed(tokenizer: MidiTokenizer):
    """
    Tokenize your own recording. Returns (tokens, pitches).

    We take the END of the clip as the prompt: the model continues from
    wherever the context stops, so the last bars matter most.
    """
    if not os.path.exists(SEED_MIDI_PATH):
        raise FileNotFoundError(
            f"No seed MIDI at {SEED_MIDI_PATH}.\n"
            "In Ableton: right-click your MIDI clip -> Export MIDI Clip... "
            "and save it there."
        )

    tokens = tokenizer.midi_to_tokens(SEED_MIDI_PATH)

    if len(tokens) == 0:
        raise ValueError(
            f"{SEED_MIDI_PATH} tokenized to nothing. "
            "Is the clip empty, or is it a drum track? "
            "The tokenizer skips drum instruments."
        )

    import pretty_midi
    pm = pretty_midi.PrettyMIDI(SEED_MIDI_PATH)
    pitches = [n.pitch for inst in pm.instruments if not inst.is_drum
               for n in inst.notes]

    return np.array(tokens[-SEED_CONTEXT_TOKENS:], dtype=np.int32), pitches


def seed_pitch_classes(pitches, max_classes: int = 7):
    """
    The pitch classes you actually played, most common first.
    Used to keep the generated part in your key.
    """
    counts = Counter(p % 12 for p in pitches)
    return {pc for pc, _ in counts.most_common(max_classes)}


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def fold_into_range(pitch: int, lo: int, hi: int) -> int:
    """Move a pitch into [lo, hi] by whole octaves, preserving pitch class."""
    if hi - lo < 12:
        # Range too narrow to fold into reliably; widen it.
        lo, hi = lo - 6, hi + 6
    while pitch < lo:
        pitch += 12
    while pitch > hi:
        pitch -= 12
    return max(0, min(127, pitch))


def snap_to_classes(pitch: int, allowed: set) -> int:
    """Move a pitch to the nearest allowed pitch class."""
    if not allowed or pitch % 12 in allowed:
        return pitch
    for offset in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6):
        if (pitch + offset) % 12 in allowed:
            return max(0, min(127, pitch + offset))
    return pitch


def thin_by_onset_gap(notes, min_gap: float, chord_window: float = 0.05):
    """
    Keep only note starts that are at least min_gap apart.

    Notes landing within chord_window of each other count as one event, so
    chords survive intact instead of being pulled apart.
    """
    if min_gap <= 0:
        return notes

    kept = []
    last_kept_start = None

    for n in sorted(notes, key=lambda n: n.start):
        if last_kept_start is None:
            kept.append(n)
            last_kept_start = n.start
        elif n.start - last_kept_start <= chord_window:
            kept.append(n)          # part of the same chord
        elif n.start - last_kept_start >= min_gap:
            kept.append(n)
            last_kept_start = n.start

    return kept


def limit_polyphony(notes, max_voices: int):
    """Drop notes that would push the texture past max_voices."""
    if max_voices <= 0:
        return notes

    kept = []
    for n in notes:
        active = sum(1 for k in kept if k.start <= n.start < k.end)
        if active < max_voices:
            kept.append(n)
    return kept


def postprocess(notes, seed_pitches):
    """
    Turn the model's output into something playable.

    Order matters here. Thinning has to happen before lengthening, otherwise
    stretched notes get chopped back up by the overlap fix and you end up with
    slivers instead of long tones.
    """
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))

    # 1. Time
    if TIME_STRETCH != 1.0:
        for n in notes:
            n.start *= TIME_STRETCH
            n.end *= TIME_STRETCH

    # 2. Pitch: into your key and your octave range
    if seed_pitches:
        lo, hi = min(seed_pitches), max(seed_pitches)
        allowed = seed_pitch_classes(seed_pitches) if SNAP_TO_SEED_KEY else set()

        for n in notes:
            if SNAP_TO_SEED_KEY:
                n.pitch = snap_to_classes(n.pitch, allowed)
            if FOLD_TO_SEED_RANGE:
                n.pitch = fold_into_range(n.pitch, lo, hi)

    # 3. Thin out the texture before touching lengths
    notes = thin_by_onset_gap(notes, MIN_ONSET_GAP)
    notes = limit_polyphony(notes, MAX_POLYPHONY)

    # 4. Drop grace-note debris. Snapping pitches piles up near-duplicates;
    #    without this they survive as clicks. Deliberately a small fixed
    #    threshold - scaling it with MIN_NOTE_SECONDS would delete the whole
    #    take, since raw model notes are ~0.08s to begin with.
    notes = [n for n in notes if n.end - n.start >= 0.03]

    # 5. Lengthen, but never past the next note on the same pitch
    if MIN_NOTE_SECONDS > 0:
        next_start = {}
        for n in reversed(notes):
            n.end = max(n.end, min(
                n.start + MIN_NOTE_SECONDS,
                next_start.get(n.pitch, float("inf"))
            ))
            next_start[n.pitch] = n.start

    # 6. Lengthening created new overlaps, so enforce the limit again
    notes = limit_polyphony(notes, MAX_POLYPHONY)

    # 7. Final safety: no pitch overlapping itself
    last = {}
    for n in notes:
        prev = last.get(n.pitch)
        if prev is not None and prev.end > n.start:
            prev.end = n.start
        last[n.pitch] = n

    notes = [n for n in notes if n.end - n.start > 0.05]

    # 8. Start the clip where the music starts
    if TRIM_LEADING_SILENCE and notes:
        offset = min(n.start for n in notes)
        for n in notes:
            n.start -= offset
            n.end -= offset

    return notes


def describe(label, notes):
    if not notes:
        print(f"  {label}: empty")
        return
    span = max(n.end for n in notes) - min(n.start for n in notes)
    durs = sorted(n.end - n.start for n in notes)
    per_sec = len(notes) / span if span > 0 else 0.0
    print(
        f"  {label}: {len(notes)} notes, {span:.1f}s, "
        f"{per_sec:.2f} notes/sec, "
        f"median length {durs[len(durs)//2]:.2f}s"
    )


# ---------------------------------------------------------------------------


def main():
    cfg = TokenConfig(dt=0.02, max_shift=100)
    tokenizer = MidiTokenizer(cfg)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    checkpoint = torch.load("data/gru_best.pt", map_location=device)
    vocab_size = int(checkpoint["vocab_size"])

    model = GRUModel(vocab_size=vocab_size).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    seed_tokens, seed_pitches = load_seed(tokenizer)
    print(f"seed: {SEED_MIDI_PATH}, {len(seed_tokens)} tokens, "
          f"{len(seed_pitches)} notes")

    if SNAP_TO_SEED_KEY and seed_pitches:
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        pcs = sorted(seed_pitch_classes(seed_pitches))
        print("key from your clip:", " ".join(names[pc] for pc in pcs))

    generated = generate_tokens(
        model=model,
        seed_tokens=seed_tokens,
        num_new_tokens=NUM_NEW_TOKENS,
        device=device,
        cfg=cfg,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        sparsity=SPARSITY,
        max_seconds=MAX_OUTPUT_SECONDS,
        max_gap_seconds=MAX_GAP_SECONDS,
    )

    output_tokens = generated[len(seed_tokens):] if NEW_MATERIAL_ONLY else generated

    on, off, shift = token_mix(output_tokens, cfg)
    print(f"tokens: {len(output_tokens)} "
          f"({on} note-on, {off} note-off, {shift} wait)")

    if on == 0:
        print(
            "\nThe model emitted no notes at all - only silence.\n"
            f"SPARSITY is currently {SPARSITY}; lower it (try 1.5) or raise "
            f"TOP_K (currently {TOP_K})."
        )
        return

    pm = tokenizer.tokens_to_pretty_midi(
        output_tokens,
        program=0,
        initial_tempo=PROJECT_BPM,
    )

    print("density:")
    raw_notes = list(pm.instruments[0].notes)
    describe("raw model output", raw_notes)

    cleaned = postprocess(raw_notes, seed_pitches)
    describe("after cleanup  ", cleaned)

    if not cleaned:
        print(
            "\nEverything was filtered out during cleanup.\n"
            f"Loosen MIN_ONSET_GAP (currently {MIN_ONSET_GAP}) or "
            f"MAX_POLYPHONY (currently {MAX_POLYPHONY})."
        )
        return

    pm.instruments[0].notes = cleaned

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    pm.write(OUT_PATH)
    print(f"saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
