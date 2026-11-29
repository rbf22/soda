#!/usr/bin/env python3
"""Check the LimeTree token-vs-word perplexity conversion.

Relationship (when within-word tokens have similar average loss):
    log(PPL_word) = (tokens_per_word) * log(PPL_token)
The paper's own PG-19 pair (10.84 token, 37.49 word) implies the factor.
"""
import math


def main():
    pg_token, pg_word = 10.84, 37.49
    factor = math.log(pg_word) / math.log(pg_token)
    wiki_token = 19.0
    wiki_at_pg_factor = wiki_token ** factor
    wiki_at_1_3 = wiki_token ** 1.3
    print(f"PG-19 implied tokens/word = ln({pg_word}) / ln({pg_token}) = {factor:.3f}")
    print(f"WikiText token PPL {wiki_token} -> word PPL at {factor:.3f}: {wiki_at_pg_factor:.1f}")
    print(f"WikiText token PPL {wiki_token} -> word PPL at 1.3:          {wiki_at_1_3:.1f}")
    print("Range ~46-88 word-level; both are behind Transformer-XL 36.3 (word-level).")
    print("Caveat: the conversion assumes comparable average token loss within words.")


if __name__ == "__main__":
    main()
