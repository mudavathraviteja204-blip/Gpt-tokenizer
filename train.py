"""CLI: python train.py data.txt --vocab-size 1000 --out my_tokenizer.json"""
import argparse

from bpe_tokenizer import GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN, GPTTokenizer

p = argparse.ArgumentParser()
p.add_argument("text_file")
p.add_argument("--vocab-size", type=int, default=1000)
p.add_argument("--pattern", choices=["gpt2", "gpt4"], default="gpt4")
p.add_argument("--out", default="my_tokenizer.json")
args = p.parse_args()

with open(args.text_file, encoding="utf-8") as f:
    text = f.read()

tok = GPTTokenizer(GPT2_SPLIT_PATTERN if args.pattern == "gpt2" else GPT4_SPLIT_PATTERN)
tok.train(text, args.vocab_size, verbose=True)
tok.register_special_tokens({"<|endoftext|>": len(tok.vocab)})
tok.save(args.out)
print(f"saved {args.out} (vocab {len(tok.vocab)} + {len(tok.special_tokens)} special)")