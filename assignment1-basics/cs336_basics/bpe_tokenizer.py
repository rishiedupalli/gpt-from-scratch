VOCAB_SIZE = 2^12

def generate_adjacent_pairs(tokens):
    i = tokens[:-1]
    j = tokens[1:]
    return zip(i,j)

def count_adjacent_pairs(tokens):

    frequencies = {}

    for pair in generate_adjacent_pairs(tokens):
        frequencies[pair] = frequencies.get(pair, 0) + 1

    return frequencies

def select_best_pair(frequencies):
    return max(frequencies, key=lambda token: (frequencies[token], token))

def merge_adjacent(tokens, pair):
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
    vocab = {i : bytes([i]) for i in range(256)}
    merges = []

    text = tokens

    while (len(vocab) < vocab_size):
        frequencies_dict = count_adjacent_pairs(text)
        if not frequencies_dict:
            break
        combined_pair = select_best_pair(frequencies_dict)
        merged_tokens = merge_adjacent(text, combined_pair)
        text = merged_tokens
        vocab[len(vocab)] = combined_pair[0] + combined_pair[1]
        merges.append(combined_pair)

    return vocab, merges