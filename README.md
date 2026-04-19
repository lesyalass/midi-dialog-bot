# MIDI Dialog Bot

A small ML/music pet project built with Python, PyTorch, and Ableton Live.

## What it does
- loads MIDI files from the MAESTRO dataset
- tokenizes MIDI into event-based tokens
- trains a GRU model to predict the next token
- generates new MIDI sequences from the trained model

## Project structure
- `src/tokenizer.py` - MIDI <-> token conversion
- `src/model_gru.py` - GRU model
- `scripts/midi_smoke_test.py` - test MIDI output to Ableton
- `scripts/run_tokenize.py` - tokenize MIDI files into dataset.npz
- `scripts/train_gru.py` - train the GRU model
- `scripts/generate_midi.py` - generate a MIDI file from the trained model

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt 