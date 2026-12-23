CONST_Vocab = {i : bytes([i]) for i in range(256)}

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

vocab[]