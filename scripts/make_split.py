"""Create the shared split once, or verify it if it already exists.

Usage (from the repo root):
    python -m scripts.make_split

Downloads IMDB from Hugging Face on first use. If splits/imdb_seed42.json is
missing, it is created; commit it. If it exists, the downloaded data is checked
against its fingerprints.
"""

from collections import Counter

from src import data


def main():
    if data.SPLIT_FILE.exists():
        splits = data._load_verified()
        print(f"Verified existing split: {data.SPLIT_FILE}")
    else:
        splits = data.create_split()
        print(f"Created split: {data.SPLIT_FILE} (commit this file)")
    for name, d in splits.items():
        print(f"  {name:5s} n={len(d):6d} labels={dict(sorted(Counter(d['label']).items()))}")
    for n in data.TRAIN_SIZES:
        labels = Counter(splits["train"].select(range(n))["label"])
        print(f"  train[:{n}] labels={dict(sorted(labels.items()))}")


if __name__ == "__main__":
    main()
