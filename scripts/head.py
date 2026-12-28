import numpy as np
from data import load_data
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

MODEL = "8M"
train, valid, test = load_data()
X_train = np.load(f"../data/emb_esm2_{MODEL}_train.npy")
X_test = np.load(f"../data/emb_esm2_{MODEL}_test.npy")
X_valid = np.load(f"../data/emb_esm2_{MODEL}_valid.npy")

y_train = train["label"]
y_test = test["label"]
y_valid = valid["label"]

alphas = np.logspace(-3, 3, 13)
scores = []

assert(X_train.shape[0] == len(y_train))
print(X_train.shape)

for a in alphas:
    m = Ridge(alpha=a).fit(X_train, y_train)
    p = m.predict(X_valid)
    s = spearmanr(y_valid, p).statistic
    scores.append((a, s))
    print(f"alpha={a:.4f} valid Spearman={s:.4f}")

best_alpha = max(scores, key=lambda pair: pair[1])[0]
print(f"chosen alpha: {best_alpha}")
assert(X_train.shape[0] == len(y_train))
print(X_train.shape)

model = Ridge(alpha=best_alpha).fit(X_train, y_train)
preds = model.predict(X_test)
spearman = spearmanr(y_test, preds).statistic
rmse = np.sqrt(mean_squared_error(y_test, preds)) * 27
print(f"Spearman: {spearman:.4f}")
print(f"RMSE: {rmse:.4f}")
