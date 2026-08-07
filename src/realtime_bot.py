import time
from typing import List, Tuple

import numpy as np
import torch
import mido

from src.midi_io import find_port, MidiInputListener, MidiOutputSender
from src.model_gru import GRUModel
from src.tokenizer import MidiTokenizer, TokenConfig


# ---------------------------------------------------------------------------
# MIDI routing
#
# You need TWO separate IAC buses, otherwise the bot hears its own reply and
# generates a reply to itself, forever.
#
# In Audio MIDI Setup -> MIDI Studio -> double-click IAC Driver:
#   - tick "Device is online"
#   - add a second port with "+" so you have "Bus 1" and "Bus 2"
#
# IN_PORT_HINT  = the bus Ableton sends YOUR playing to
# OUT_PORT_HINT = the bus the bot replies on
#
# These are substring matches, so "Bus 1" matches "IAC Driver Bus 1".
# ---------------------------------------------------------------------------

IN_PORT_HINT = "Bus 1"
OUT_PORT_HINT = "Bus 2"


class RealtimeCallResponseBot:
    def __init__(
        self,
        in_port_hint: str = IN_PORT_HINT,
        out_port_hint: str = OUT_PORT_HINT,
    ):
        self.cfg = TokenConfig(dt=0.02, max_shift=100)
        self.tokenizer = MidiTokenizer(self.cfg)

        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print("device:", self.device)

        checkpoint = torch.load("data/gru_best.pt", map_location=self.device)
        self.vocab_size = int(checkpoint["vocab_size"])

        self.model = GRUModel(vocab_size=self.vocab_size).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        self.in_port_name = find_port(in_port_hint, is_input=True)
        self.out_port_name = find_port(out_port_hint, is_input=False)

        if self.in_port_name == self.out_port_name:
            raise RuntimeError(
                f"Input and output resolved to the same port: {self.in_port_name}\n"
                "The bot would hear its own reply and loop forever.\n"
                "Create a second IAC bus in Audio MIDI Setup and set "
                "IN_PORT_HINT / OUT_PORT_HINT to different buses."
            )

        self.midi_out = MidiOutputSender(self.out_port_name)
        self.listener = MidiInputListener(self.in_port_name, self.on_midi_message)

        # Phrase buffer: list of (timestamp, mido.Message)
        self.phrase_messages: List[Tuple[float, mido.Message]] = []

        # Last time we received note activity
        self.last_note_time = 0.0

        # If silence is longer than this, we consider the phrase finished
        self.silence_threshold = 0.5

        # Prevent repeated triggering on the same phrase
        self.awaiting_new_phrase = False

        # While the bot is playing its answer we ignore all input. Second line
        # of defence against feedback if the two buses are cross-routed.
        self.is_playing = False

    def on_midi_message(self, msg: mido.Message):
        """
        Called every time a new MIDI message arrives from Ableton.
        """
        if self.is_playing:
            return

        now = time.time()

        if msg.type in ("note_on", "note_off"):
            # Ignore note_on with velocity 0? In MIDI it is equivalent to note_off.
            if msg.type == "note_on" and msg.velocity == 0:
                msg = mido.Message("note_off", note=msg.note, velocity=0, channel=msg.channel)

            self.phrase_messages.append((now, msg))
            self.last_note_time = now
            self.awaiting_new_phrase = True

            print(f"[IN] {msg}")

    def phrase_to_tokens(self, phrase_messages: List[Tuple[float, mido.Message]]) -> np.ndarray:
        """
        Convert a captured live phrase into the same event-token format
        used during training.
        """
        if not phrase_messages:
            return np.array([], dtype=np.int32)

        tokens = []
        t0 = phrase_messages[0][0]
        prev_t = t0

        for t, msg in phrase_messages:
            delta_t = t - prev_t

            if delta_t > 0:
                steps = int(round(delta_t / self.cfg.dt))
                while steps > 0:
                    s = min(steps, self.cfg.max_shift)
                    tokens.append(self.cfg.time_base + (s - 1))
                    steps -= s

            if msg.type == "note_on":
                tokens.append(self.cfg.note_on_base + int(msg.note))
            elif msg.type == "note_off":
                tokens.append(self.cfg.note_off_base + int(msg.note))

            prev_t = t

        return np.array(tokens, dtype=np.int32)

    def sample_next_token(self, logits: torch.Tensor, temperature: float = 0.8, top_k: int = 20) -> int:
        """
        Sample from logits with temperature and top-k filtering.
        This makes the output less chaotic than plain multinomial sampling.
        """
        logits = logits / temperature

        if top_k is not None and top_k > 0:
            values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)))
            filtered = torch.full_like(logits, float("-inf"))
            filtered[indices] = values
            logits = filtered

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        return int(next_token.item())

    def generate_reply_tokens(self, seed_tokens: np.ndarray, num_new_tokens: int = 96) -> np.ndarray:
        """
        Generate a short reply from the live phrase tokens.
        """
        if len(seed_tokens) == 0:
            return np.array([], dtype=np.int32)

        # Keep prompt short and recent
        max_prompt = 128
        seed_tokens = seed_tokens[-max_prompt:]

        generated = list(seed_tokens.astype(int))
        h = None

        with torch.no_grad():
            # Warm up the GRU hidden state on all prompt tokens except last
            for token in generated[:-1]:
                x = torch.tensor([[token]], dtype=torch.long, device=self.device)
                _, h = self.model(x, h)

            current_token = generated[-1]

            for _ in range(num_new_tokens):
                x = torch.tensor([[current_token]], dtype=torch.long, device=self.device)
                logits, h = self.model(x, h)

                next_logits = logits[0, 0]
                next_token = self.sample_next_token(next_logits, temperature=0.8, top_k=20)

                generated.append(next_token)
                current_token = next_token

        # Return only the new part, not the full prompt + new tokens
        return np.array(generated[len(seed_tokens):], dtype=np.int32)

    def play_reply(self, reply_tokens: np.ndarray):
        """
        Turn generated tokens into MIDI notes and send them out in real time.
        """
        current_time = 0.0
        active_notes = {}

        events = []

        for token in reply_tokens:
            token = int(token)

            if 0 <= token < 128:
                pitch = token - self.cfg.note_on_base
                active_notes[pitch] = current_time
                events.append((current_time, "on", pitch))

            elif 128 <= token < 256:
                pitch = token - self.cfg.note_off_base
                events.append((current_time, "off", pitch))
                if pitch in active_notes:
                    del active_notes[pitch]

            elif self.cfg.time_base <= token < self.cfg.vocab_size:
                shift_steps = (token - self.cfg.time_base) + 1
                current_time += shift_steps * self.cfg.dt

        start_wall = time.time()

        for event_time, event_type, pitch in events:
            while time.time() - start_wall < event_time:
                time.sleep(0.001)

            # Keep pitches in a musical piano range
            pitch = max(36, min(96, pitch))

            if event_type == "on":
                self.midi_out.note_on(pitch, velocity=80)
            else:
                self.midi_out.note_off(pitch, velocity=0)

        # Safety: turn off all notes in the playable range
        for pitch in range(36, 97):
            self.midi_out.note_off(pitch, velocity=0)

    def run(self):
        print("Starting realtime call-response bot...")
        print("Play a short phrase in Ableton, then pause for ~0.5 sec.")
        self.listener.start()

        try:
            while True:
                now = time.time()

                if self.awaiting_new_phrase and self.phrase_messages:
                    silence_duration = now - self.last_note_time

                    if silence_duration >= self.silence_threshold:
                        print("[BOT] Phrase ended. Generating reply...")

                        phrase_tokens = self.phrase_to_tokens(self.phrase_messages)
                        print(f"[BOT] phrase token count: {len(phrase_tokens)}")

                        reply_tokens = self.generate_reply_tokens(phrase_tokens, num_new_tokens=96)
                        print(f"[BOT] reply token count: {len(reply_tokens)}")

                        self.is_playing = True
                        try:
                            self.play_reply(reply_tokens)
                        finally:
                            self.is_playing = False

                        # Drop anything captured while the bot was playing
                        self.phrase_messages = []
                        self.awaiting_new_phrase = False
                        print("[BOT] Ready. Play another phrase.")

                time.sleep(0.01)

        except KeyboardInterrupt:
            print("\nStopping bot...")
        finally:
            self.listener.stop()
            self.midi_out.close()