import json

import pandas as pd


def load_texts(
    file_path: str, text_column: str | None = None, limit: int | None = None
):
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
        if text_column is None:
            text_column = df.columns[0]
        docs = df[text_column].astype(str).tolist()
    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            docs = [ln.strip() for ln in f if ln.strip()]
    elif file_path.endswith(".jsonl"):
        docs = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    # try common keys
                    key = text_column or "text"
                    docs.append(str(item.get(key, "")))
                except json.JSONDecodeError:
                    continue
    else:
        raise ValueError(f"Unsupported file type for: {file_path}")

    if limit is not None:
        docs = docs[:limit]
    return docs
