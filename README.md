# GPT Tokenizer from Scratch

A GPT-style **Byte Pair Encoding (BPE) tokenizer** written in pure Python, with a
**Streamlit** UI to train it, visualise tokens and compare against **tiktoken**.

## Features
- BPE training on raw UTF-8 bytes (256 base tokens + learned merges)
- GPT-2 and GPT-4 style regex pre-splitting (merges never cross word boundaries)
- Special tokens (`<|endoftext|>`) with `allowed_special` control to avoid injection
- Save / load as JSON
- Streamlit app: train, colour-coded token view, bytes/token metrics, merge table, tiktoken comparison
- Unit tests (round trip for unicode/emoji, special tokens, save/load)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
python -m pytest            # tests
python train.py data.txt --vocab-size 1000 --out my_tokenizer.json   # CLI training
```

## How it works
```
text -> regex split -> UTF-8 bytes -> count pairs -> merge most frequent -> repeat until vocab_size
```
Encoding replays the learned merges in the order they were learned.

## Project layout
| File | Purpose |
|---|---|
| `bpe_tokenizer.py` | Tokenizer: train, encode, decode, special tokens, save/load |
| `app.py` | Streamlit UI |
| `train.py` | Command-line training |
| `tests/` | pytest suite |

## Limitations / next steps
- Python merge loop is slow on large corpora (tiktoken uses Rust)
- Trained on small text, so vocab is far weaker than GPT-2/GPT-4
- Ideas: load tiktoken ranks, benchmark speed, add a multilingual dataset