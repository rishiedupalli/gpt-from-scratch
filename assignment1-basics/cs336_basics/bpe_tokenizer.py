# Imports and constants

import regex as re
from collections.abc import Iterator, Sequence

from cs336_basics.pretokenization_example import find_chunk_boundaries
from multiprocessing import Pool

VOCAB_SIZE: int = 2**12

PAT: str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

# Pretokenization

def pretokenize(text: str) -> list[str]:
    """Split text into ordered pre-tokens, preserving whitespace and punctuation.

    Args:
        text: Input text to split.

    Returns:
        A list of pre-token strings in their original order.
    """
    return re.findall(PAT, text)

def split_on_special_tokens(rawtext: str, special_tokens: list[str]) -> list[str]:

    if not special_tokens:
        return [rawtext]

    escaped_tokens = [re.escape(token) for token in special_tokens]
    regex_pattern = "|".join(escaped_tokens)

    text_parts = re.split(regex_pattern, rawtext)
    return text_parts



def text_to_bytes(text: str) -> list[bytes]:
    """Return each byte of the UTF-8 encoding as a separate one-byte object.

    Args:
        text: Unicode text to encode.

    Returns:
        A list of one-byte objects in UTF-8 byte order.
    """
    return [bytes([x]) for x in text.encode("UTF-8")]

def pretokenize_to_bytes(text: str) -> list[list[bytes]]:
    """Return a separate sequence of UTF-8 byte tokens for each pre-token.

    Args:
        text: Input text to split and encode.

    Returns:
        A list of byte sequences, one for each pre-token in input order.
    """
    substrings = pretokenize(text)
    return [text_to_bytes(substr) for substr in substrings]

def count_pretokens(sequences: list[list[bytes]]) -> dict[tuple[bytes, ...], int]:
    """Return a count of the number of pretokens per each sequence.

    Args:
        sequences: Token sequences, one per pre-token occurrence.

    Returns:
        dict: count of number of similar pretokens in sequence.
    """
    frequencies: dict[tuple[bytes, ...], int] = {}

    for tokenSequence in sequences:
        frequencies[tuple(tokenSequence)] = frequencies.get(tuple(tokenSequence), 0) + 1

    return frequencies 

def count_corpus_pairs(pretokenFrequencies: dict[tuple[bytes, ...], int]) -> dict[tuple[bytes, bytes], int]:
    """Count adjacent token pairs across the corpus without crossing pre-token boundaries.

    Each pair's count within a pre-token is weighted by how often that
    pre-token occurs in the corpus.

    Args:
        pretokenFrequencies: A dictionary mapping each unique pre-token
            to its occurrence count.

    Returns:
        A dictionary mapping each adjacent token pair to its total count
        in the corpus, including overlapping occurrences.
    """

    accumulatedFrequencies = {}

    for pretoken in pretokenFrequencies.items():
        pretoken_i, pretokenfreq = pretoken
        if len(pretoken_i) < 2:
            continue
        else:
            count = count_adjacent_pairs(pretoken_i)
            for token in count.items():
                token_i, tokenfreq = token
                accumulatedFrequencies[token_i] = accumulatedFrequencies.get(token_i, 0) + tokenfreq * pretokenfreq

                

    return accumulatedFrequencies

# Tokenizer

def generate_adjacent_pairs(
    tokens: Sequence[bytes]
) -> Iterator[tuple[bytes, bytes]]:
    """Return an iterator over consecutive token pairs in left-to-right order.

    Args:
        tokens: Ordered tokens from a single sequence.

    Returns:
        An iterator over adjacent pairs, empty for fewer than two tokens.
    """

    i = tokens[:-1]
    j = tokens[1:]

    return zip(i, j)

def count_adjacent_pairs(
    tokens: Sequence[bytes]
) -> dict[tuple[bytes, bytes], int]:
    """Count all adjacent token pairs, including overlapping occurrences.

    Args:
        tokens: Ordered tokens from a single sequence.

    Returns:
        A dictionary mapping each adjacent pair to its occurrence count.
    """

    frequencies: dict[tuple[bytes, bytes], int] = {}

    for pair in generate_adjacent_pairs(tokens):
        frequencies[pair] = frequencies.get(pair, 0) + 1

    return frequencies

def select_best_pair(
    frequencies: dict[tuple[bytes, bytes], int]
) -> tuple[bytes, bytes]:
    """Return the most frequent pair, breaking ties in favor of the lexicographically greatest pair.

    Raise ValueError if the frequency mapping is empty.

    Args:
        frequencies: A nonempty mapping from token pairs to their counts.

    Returns:
        The lexicographically greatest pair among those with the highest count.
    """

    return max(
        frequencies,
        key=lambda token: (frequencies[token], token)
    )

def merge_adjacent(
    tokens: list[bytes],
    pair: tuple[bytes, bytes]
) -> list[bytes]:
    """Return a new list with non-overlapping matches of the pair merged from left to right.

    Args:
        tokens: Ordered tokens from a single sequence.
        pair: The two consecutive tokens to merge, in order.

    Returns:
        A new list with each matched pair replaced by its concatenated bytes.
    """

    merged_tokens: list[bytes] = []
    i: int = 0

    while i < len(tokens):
        adj = tokens[i:i+2]

        if tuple(adj) == pair:
            merged_tokens.append(adj[0] + adj[1])
            i += 2
        else:
            merged_tokens.append(tokens[i])
            i += 1

    return merged_tokens

def merge_corpus(
        pretokens: dict[tuple[bytes, ...], int],
        pair: tuple[bytes, bytes]
) -> dict[tuple[bytes, ...], int]:
    """Apply one BPE merge within each pre-token in the corpus.

    Merge non-overlapping matches from left to right. Keep pre-tokens
    that do not contain the pair unchanged.

    Args:
        pretokens: A mapping from each token sequence to its occurrence count.
        pair: The ordered pair of adjacent tokens to merge.

    Returns:
        A dictionary mapping the resulting token sequences to their
        occurrence counts. The total number of pre-token occurrences
        stays the same.
    """

    merged_corpus_pairs: dict[tuple[bytes, ...], int] = {}

    for pretoken in pretokens.items():
        pretoken_i, pretokenfreq = pretoken
        if pair[0] in pretoken_i:
            sequence = list(pretoken_i)
            merged_corpus_list = merge_adjacent(sequence, pair)
            merged_corpus_pairs[tuple(merged_corpus_list)] = pretokenfreq
        else:
            merged_corpus_pairs[pretoken_i] = pretokenfreq

    return merged_corpus_pairs

def process_chunk(input_path: str, start: int, end: int, special_tokens: list[str]) -> dict[tuple[bytes, ...], int]:

    all_pretokens = []

    with open(input_path, "rb") as file:
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")

    for subtext in split_on_special_tokens(chunk, special_tokens):
        pretokens = pretokenize_to_bytes(subtext)
        all_pretokens.extend(pretokens)

    text = count_pretokens(all_pretokens)

    return text

def train_bpe(
    input_path: str,
    vocab_size: int = VOCAB_SIZE,
    special_tokens: list[str] = []
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train BPE on a string of text and return the ID-to-bytes vocabulary and ordered merges.

    Training starts with all 256 byte values and stops when the vocabulary
    reaches the target size or no adjacent pairs remain.

    Args:
        text: Initial text to tokenize.
        vocab_size: Target vocabulary size, including the 256 initial bytes.

    Returns:
        A tuple containing the token ID-to-bytes dictionary and the list of
        merged pairs in the order they were learned.
    """

    vocab: dict[int, bytes] = {
        i: bytes([i]) for i in range(256)
    }

    for special_token in special_tokens:
        vocab[len(vocab)] = special_token.encode("UTF-8")

    merges: list[tuple[bytes, bytes]] = []

    all_text = []

    with open(input_path, "rb") as file:
        num_processes = 4
        boundaries = find_chunk_boundaries(file, num_processes, b"<|endoftext|>")

        arguments = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            arguments.append((input_path, start, end, special_tokens))
            
        
        with Pool(processes=num_processes) as pool:
            all_text = pool.starmap(process_chunk, arguments)

    
    text = {}

    for d in all_text:
        for token in d.items():
            token_i, tokenfreq = token
            text[token_i] = text.get(token_i, 0) + tokenfreq


    while len(vocab) < vocab_size:

        frequencies_dict = count_corpus_pairs(text)

        if not frequencies_dict:
            break

        combine_pair = select_best_pair(frequencies_dict)
        merged_tokens = merge_corpus(text, combine_pair)

        text = merged_tokens

        vocab[len(vocab)] = combine_pair[0] + combine_pair[1]
        merges.append(combine_pair)

    return vocab, merges