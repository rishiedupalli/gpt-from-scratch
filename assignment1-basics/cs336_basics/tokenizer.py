from cs336_basics.bpe_tokenizer import pretokenize_to_bytes, merge_adjacent, generate_adjacent_pairs
from collections.abc import Iterable, Iterator

import regex as re

class Tokenizer:

    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens
        if special_tokens:
            special_tokens.sort(key=len, reverse=True)
        self.priorityTable = {v: k for k, v in enumerate(self.merges)}

        if special_tokens:
            for special_token in special_tokens:
                special_token = special_token.encode("utf-8")
                if special_token not in vocab.values():
                    vocab[len(vocab)] = special_token

        self.bacov = {v: k for k,v in self.vocab.items()}


    def decode(self, ids: list[int]) -> str:
        return b"".join([self.vocab[x] for x in ids]).decode("utf-8", errors="replace")

    def encode(self, text: str) -> list[int]:

        encoding = []

        if not self.special_tokens:
            text_parts = [text]
        else:
            escaped_tokens = [re.escape(token) for token in self.special_tokens]
            regex_pattern = "|".join(escaped_tokens)
            text_parts = re.split(f"({regex_pattern})", text)


        for text in text_parts:

            if self.special_tokens and text in self.special_tokens:
                encoding.append(self.bacov[text.encode("utf-8")])
                continue

            byte_representations = pretokenize_to_bytes(text)
            for pretoken in byte_representations:

                while True:
                    freqMap = {}
                    adjacent_pairs = generate_adjacent_pairs(pretoken)

                    for pair in adjacent_pairs:
                        if pair in self.priorityTable.keys():
                            freqMap[pair] = self.priorityTable[pair]

                    if freqMap:
                        pretoken = merge_adjacent(pretoken, min(freqMap, key = lambda pair: freqMap[pair]))
                    else:
                        break

                encoding.extend(self.bacov[subtoken] for subtoken in pretoken)

        return encoding

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for subtext in iterable:
            yield from self.encode(subtext)