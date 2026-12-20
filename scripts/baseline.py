from data import load_data
from collections import Counter
import numpy as np
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

train, valid, test = load_data()

def featurize(seq):
    features = []
    features.append(len(seq))
    num_letters = Counter(seq)
    for c in "ACDEFGHIKLMNPQRSTVWY":
        features.append(num_letters[c] / len(seq))

    return features

X_train = np.array([featurize(x) for x in train["protein"]])
X_test = np.array([featurize(x) for x in test["protein"]]) 
y_train = train["label"]
y_test = test["label"]

print(X_train.shape)
print(y_train.shape)

model = Ridge(alpha=1.0).fit(X_train, y_train)
preds = model.predict(X_test)
spearman = spearmanr(y_test, preds).statistic
rmse = np.sqrt(mean_squared_error(y_test, preds)) * 27

print(f"Spearman: {spearman}")
print(f"RMSE: {rmse}")