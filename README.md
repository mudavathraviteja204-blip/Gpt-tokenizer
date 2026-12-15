# GPT Tokenizer from Scratch

> Byte Pair Encoding (BPE) in pure Python, with GPT-2/GPT-4 regex splitting, a Streamlit app, and a tiktoken comparison.

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/171203d8-ec8f-46b3-b3b0-bd7294e82d9e" />

comparsion:
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/7006c0e5-c794-46d2-bad8-9ab4b6c0d09c" />




## Overview

This project re-implements the tokenizer used by GPT models. It learns a vocabulary from raw
UTF-8 bytes by repeatedly merging the most frequent pair of tokens, and it uses the same kind of
regex pre-splitting as GPT-2 and GPT-4 so merges never cross word boundaries.

## Features

- BPE training on raw bytes (256 base tokens plus learned merges)
- GPT-2 and GPT-4 style regex split patterns
- Special tokens such as `<|endoftext|>`, with `allowed_special` to prevent injection from user text
- Save and load as JSON
- Streamlit app:
  - Train on pasted or uploaded text
  - Colour-coded token view with bytes-per-token metrics
  - Merge history table
  - Side-by-side comparison with tiktoken
  - Download the trained tokenizer
- pytest suite (8 tests)

## Quick start

```bash
git clone https://github.com/<your-username>/gpt-tokenizer-from-scratch.git
cd gpt-tokenizer-from-scratch

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m streamlit run app.py
```

Then click **Train tokenizer** in the sidebar and open the **Playground** tab.

## Command-line training

```bash
python train.py data.txt --vocab-size 1000 --pattern gpt4 --out my_tokenizer.json
```

## Use as a library

```python
from bpe_tokenizer import GPTTokenizer

tok = GPTTokenizer()
tok.train(open("data.txt", encoding="utf-8").read(), vocab_size=1000)
tok.register_special_tokens({"<|endoftext|>": len(tok.vocab)})

ids = tok.encode("Hello world!<|endoftext|>", allowed_special="all")
print(ids)
print(tok.decode(ids))

tok.save("tokenizer.json")
tok = GPTTokenizer.load("tokenizer.json")
```

## How it works

```
text -> regex split into chunks -> UTF-8 bytes -> count adjacent pairs
     -> merge the most frequent pair into a new token -> repeat until vocab_size
```

- **Training:** unique chunks are counted once with their frequency, so each merge step
  scans far less data than the raw text.
- **Encoding:** each chunk is converted to bytes, then the learned merges are applied in the
  order they were learned (earliest merge first). Results are cached per chunk.
- **Decoding:** token ids are looked up as bytes, joined, and decoded as UTF-8.
- **Special tokens:** split out before regex chunking and mapped to fixed ids. By default,
  text that contains a special token raises an error.

## Project structure

```
.
├── app.py                 # Streamlit UI
├── bpe_tokenizer.py       # tokenizer: train, encode, decode, special tokens, save/load
├── train.py               # CLI training
├── requirements.txt
├── tests/
│   └── test_tokenizer.py
└── README.md
```

## Tests

```bash
python -m pytest -v
```

Covers helper functions, Unicode and emoji round trips, special-token handling, save/load,
vocabulary consistency, and that merges stay inside regex chunks.

## Limitations and next steps

- The Python merge loop is slow on large corpora (tiktoken is implemented in Rust).
- A tokenizer trained on small text has a far weaker vocabulary than GPT-2 or GPT-4, so
  tiktoken will use fewer tokens for the same input.
- Ideas: speed benchmark against tiktoken, multilingual training data, a GitHub Actions
  workflow that runs the tests.

## Acknowledgements

Inspired by Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe) and OpenAI's
[tiktoken](https://github.com/openai/tiktoken).
