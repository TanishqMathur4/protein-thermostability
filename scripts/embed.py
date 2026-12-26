import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from data import load_data

model_name = "facebook/esm2_t6_8M_UR50D"
device = "mps"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device).eval()

def embed(seqs, batch_size=8):
    all_vecs = []

    for i in range(0, len(seqs), batch_size):
        print(i)
        batch = seqs[i: i + batch_size]

        inputs = tokenizer(batch, padding=True, truncation=True, max_length=1022, return_tensors="pt")
        inputs = inputs.to(device)

        with torch.no_grad():
            outputs = model(**inputs)

            hidden = outputs.last_hidden_state
            mask = inputs["attention_mask"]

        mask3 = mask.unsqueeze(-1)

        summed = (hidden * mask3).sum(dim=1)
        counts = mask.sum(dim=1, keepdim=True)
        pooled = summed/counts

        all_vecs.append(pooled.cpu().numpy())

    return np.vstack(all_vecs)


if __name__ == "__main__":
    train, valid, test = load_data()

    X_train = embed(train["protein"].tolist())
    np.save("../data/emb_esm2_8M_train.npy", X_train)   
    print(X_train.shape)

    X_valid = embed(valid["protein"].tolist())
    np.save("../data/emb_esm2_8M_valid.npy", X_valid)
    print(X_valid.shape)

    X_test = embed(test["protein"].tolist())
    np.save("../data/emb_esm2_8M_test.npy", X_test)
    print(X_test.shape)




        