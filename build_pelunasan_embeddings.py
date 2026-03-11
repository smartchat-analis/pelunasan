import os
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from openai import OpenAI

PAIR_PATH = "data/pelunasan_pairs_scored.json"
SAVE_PATH = "model/pelunasan_pairs_scored_embeddings.jsonl"
MODEL = "text-embedding-3-large"


# Function: load pairs from JSON.
def load_pairs(path):
    return pd.read_json(path)


# Function: normalize text for embedding (user query only).
def build_text_for_embedding(user_message: str):
    return (user_message or "").strip().lower()


# Function: generate one embedding vector.
def generate_embedding(client, text: str):
    res = client.embeddings.create(model=MODEL, input=text)
    return res.data[0].embedding


def main():
    df = load_pairs(PAIR_PATH)
    print("Rows loaded:", len(df))

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    df["text_for_embedding"] = df["user_message"].apply(build_text_for_embedding)

    tqdm.pandas()
    df["embedding"] = df["text_for_embedding"].progress_apply(lambda t: generate_embedding(client, t))

    Path(SAVE_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_json(SAVE_PATH, orient="records", lines=True, force_ascii=False)
    print("Saved:", SAVE_PATH)


if __name__ == "__main__":
    main()
