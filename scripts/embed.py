import torch
import numpy as np
import argparse
from transformers import AutoTokenizer, AutoModel
from data import load_data


def pick_device():
    if torch.cuda.is_available(): 
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

parser = argparse.ArgumentParser()
parser.add_argument("--device", default=pick_device())
parser.add_argument("--model", choices=["8M", "35M", "150M"], required=True)
args = parser.parse_args()

print(args.device)

MODELS = {
    "8M": {
        "id": "facebook/esm2_t6_8M_UR50D",
        "revision": "c731040fcd8d73dceaa04b0a8e6329b345b0f5df",
    },
    "35M": {
        "id": "facebook/esm2_t12_35M_UR50D",
        "revision": "6fbf070e65b0b7291e7bbcd451118c216cff79d8",
    },
    "150M": {
        "id": "facebook/esm2_t30_150M_UR50D",
        "revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
    },
}
cfg = MODELS[args.model]
model_name = cfg["id"]
device = args.device
tokenizer = AutoTokenizer.from_pretrained(model_name, revision=cfg["revision"])
model = AutoModel.from_pretrained(model_name, revision=cfg["revision"]).to(device).eval()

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
    np.save(f"../data/emb_esm2_{args.model}_train.npy", X_train)
    print(X_train.shape)

    X_valid = embed(valid["protein"].tolist())
    np.save(f"../data/emb_esm2_{args.model}_valid.npy", X_valid)
    print(X_valid.shape)

    X_test = embed(test["protein"].tolist())
    np.save(f"../data/emb_esm2_{args.model}_test.npy", X_test)
    print(X_test.shape)



        