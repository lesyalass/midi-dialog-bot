from dataclasses import dataclass
import numpy as np
import pretty_midi


@dataclass
class TokenConfig:
    dt: float = 0.02
    max_shift: int = 100

    @property
    def note_on_base(self) -> int:
        return 0

    @property
    def note_off_base(self) -> int:
        return 128

    @property
    def time_base(self) -> int:
        return 256

    @property
    def vocab_size(self) -> int:
        return self.time_base + self.max_shift


class MidiTokenizer:
    def __init__(self, cfg: TokenConfig):
        self.cfg = cfg

    def midi_to_tokens(self, path: str) -> np.ndarray:
        pm = pretty_midi.PrettyMIDI(path)

        notes = []
        for inst in pm.instruments:
            if inst.is_drum:
                continue
            notes.extend(inst.notes)

        if not notes:
            return np.array([], dtype=np.int32)

        events = []
        for n in notes:
            events.append((n.start, "on", int(n.pitch)))
            events.append((n.end, "off", int(n.pitch)))

        events.sort(key=lambda x: (x[0], 0 if x[1] == "off" else 1))

        tokens = []
        t_prev = events[0][0]

        for t, typ, pitch in events:
            delta_t = t - t_prev
            if delta_t > 0:
                steps = int(round(delta_t / self.cfg.dt))
                while steps > 0:
                    s = min(steps, self.cfg.max_shift)
                    tokens.append(self.cfg.time_base + (s - 1))
                    steps -= s

            if typ == "on":
                tokens.append(self.cfg.note_on_base + pitch)
            else:
                tokens.append(self.cfg.note_off_base + pitch)

            t_prev = t

        return np.array(tokens, dtype=np.int32)

    def tokens_to_pretty_midi(
        self,
        tokens: np.ndarray,
        program: int = 0,
        initial_tempo: float = 120.0
    ) -> pretty_midi.PrettyMIDI:
        """
        Convert a token sequence back into a PrettyMIDI object.

        program=0 means Acoustic Grand Piano.
        initial_tempo is written into the file so a DAW maps the notes onto
        the right bars. Set it to your project's BPM.
        """
        pm = pretty_midi.PrettyMIDI(initial_tempo=initial_tempo)
        instrument = pretty_midi.Instrument(program=program)

        current_time = 0.0

        # active_notes stores note start times:
        # key = pitch, value = start_time
        active_notes = {}

        for token in tokens:
            token = int(token)

            # NOTE ON: 0..127
            if 0 <= token < 128:
                pitch = token - self.cfg.note_on_base

                # If the same pitch is already active, close it first
                if pitch in active_notes:
                    start_time = active_notes[pitch]
                    end_time = current_time
                    if end_time > start_time:
                        instrument.notes.append(
                            pretty_midi.Note(
                                velocity=80,
                                pitch=pitch,
                                start=start_time,
                                end=end_time
                            )
                        )

                active_notes[pitch] = current_time

            # NOTE OFF: 128..255
            elif 128 <= token < 256:
                pitch = token - self.cfg.note_off_base

                if pitch in active_notes:
                    start_time = active_notes[pitch]
                    end_time = current_time

                    if end_time > start_time:
                        instrument.notes.append(
                            pretty_midi.Note(
                                velocity=80,
                                pitch=pitch,
                                start=start_time,
                                end=end_time
                            )
                        )

                    del active_notes[pitch]

            # TIME SHIFT: 256..(256+max_shift-1)
            elif self.cfg.time_base <= token < self.cfg.vocab_size:
                shift_steps = (token - self.cfg.time_base) + 1
                current_time += shift_steps * self.cfg.dt

        # Close any notes still left open at the end
        for pitch, start_time in active_notes.items():
            end_time = current_time + self.cfg.dt
            if end_time > start_time:
                instrument.notes.append(
                    pretty_midi.Note(
                        velocity=80,
                        pitch=pitch,
                        start=start_time,
                        end=end_time
                    )
                )

        pm.instruments.append(instrument)
        return pm