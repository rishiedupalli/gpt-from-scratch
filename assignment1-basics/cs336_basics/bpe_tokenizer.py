# imports and constants

VOCAB_SIZE = 2^12

# pretokenization

def pretokenizer():
    
    return

# tokenizer

def generate_adjacent_pairs(tokens):
    """
    Generates the pairs of tokens that are adjacent, a b c -> (a,b) (b,c).

    Args:
        tokens: The tokens to pair together.

    Returns:
        zip: a zip iterator of adjacent tuples.

    """
    i = tokens[:-1]
    j = tokens[1:]
    return zip(i,j)

def count_adjacent_pairs(tokens):
    """
    Counts the frequencies of all token pairs.

    Args:
        tokens: The tokens to count non-overlapping adjacent pairs on.

    Returns:
        dict: A dictionary of pair frequencies.

    """

    frequencies = {}

    for pair in generate_adjacent_pairs(tokens):
        frequencies[pair] = frequencies.get(pair, 0) + 1

    return frequencies

def select_best_pair(frequencies):
    """
        Given a frequencies dictionary, return the next pair to consolidate based off of lexograhical hierarchy. 

    Args:
        frequencies: A frequencies dictionary

    Returns:
        tuple: The next tuple pair to consolidate.
    """

    return max(frequencies, key=lambda token: (frequencies[token], token))

def merge_adjacent(tokens, pair):
    """
        Given a set of tokens, merge any non-overlapping occurences of a given pair once. 

    Args:
        tokens: Set of tokens to perform merge on.
        pair: Tuple to merge occurence of. 

    Returns:
        merged_tokens: The tokens with all non-overlapping occurences of the pair merged. 
    """
    merged_tokens = []
    i = 0
    while (i < len(tokens)):
        adj = tokens[i:i+2]
        if tuple(adj) == pair:
            merged_tokens.append(adj[0] + adj[1])
            i+=2
        else:
            merged_tokens.append(tokens[i])
            i+=1
    return merged_tokens

def train_bpe(tokens, vocab_size=VOCAB_SIZE):
    """
        Trains the byte-pair embeddings, which involes repeatedly concatenating pairs of tokens that appear together. until the token is fully merged and keeping a history of all merged and returning the vocabulary.

    Args:
        tokens: Set of tokens to train BPE on.
        vocab_size: Maximum size of vocabulary until training is complete. 

    Returns:
        vocab: A mapping between integer token IDs and all possible byte sequences.
        merges: History of all merges that were performed.
    """
    vocab = {i : bytes([i]) for i in range(256)}
    merges = []

    text = tokens

    while (len(vocab) < vocab_size):
        frequencies_dict = count_adjacent_pairs(text)
        if not frequencies_dict:
            break
        combine_pair = select_best_pair(frequencies_dict)
        merged_tokens = merge_adjacent(text, combine_pair)
        text = merged_tokens
        vocab[len(vocab)] = combine_pair[0] + combine_pair[1]
        merges.append(combine_pair)

    return vocab, merges