import numpy as np
from data import load_data
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error

MODEL = "35M"
train, valid, test = load_data()
X_train = np.load(f"../data/emb_esm2_{MODEL}_train.npy")
X_test = np.load(f"../data/emb_esm2_{MODEL}_test.npy")

y_train = train["label"]
y_test = test["label"]

assert(X_train.shape[0] == len(y_train))
print(X_train.shape)

model = Ridge(alpha=1.0).fit(X_train, y_train)
preds = model.predict(X_test)
spearman = spearmanr(y_test, preds).statistic
rmse = np.sqrt(mean_squared_error(y_test, preds)) * 27
print(f"Spearman: {spearman:.4f}")
print(f"RMSE: {rmse:.4f}")

