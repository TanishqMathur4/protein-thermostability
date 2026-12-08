from data import load_data
from collections import Counter

train, valid, test = load_data()

def featurize(seq):
    features = []
    features.append(len(seq))
    num_letters = Counter(seq)
    for c in "ACDEFGHIKLMNPQRSTVWY":
        features.append(num_letters[c] / len(seq))

    return features

