from datasets import load_dataset

def load_data():
    ds = load_dataset('SaProtHub/Dataset-Thermostability-FLIP')

    df = ds["train"].to_pandas()
    df["protein"] = df["protein"].str[::2]

    train_df = df[df["stage"] == "train"]
    valid_df = df[df["stage"] == "valid"]
    test_df = df[df["stage"] == "test"]

    # print(len(train_df))
    # print(len(valid_df))
    # print(len(test_df))

    return train_df, valid_df, test_df

if __name__ == "__main__":
    train, valid, test = load_data()

    print(len(train))
    print(len(valid))
    print(len(test))

    all_seq = "".join(train["protein"])
    print(sorted(set(all_seq)))

    protein_lengths = train["protein"].str.len()
    too_long = protein_lengths > 1022
    print(protein_lengths.max())
    print(too_long.sum())

    overlap = set(train["protein"]) & set(test["protein"])

    print(len(overlap))

    print(train["label"].min())
    print(train["label"].max())
    print(40 + train["label"].min() * 27)
    print(40 + train["label"].max() * 27)