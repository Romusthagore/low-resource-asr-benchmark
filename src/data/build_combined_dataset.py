"""Build a merged 'all domains' dataset per language."""

import argparse
from pathlib import Path

from datasets import Audio, concatenate_datasets, load_dataset

DOMAIN_DIRS = {
    "Fleurs": "DDD-Kenya-Fleurs",
    "Culture": "DDD-Kenya-Culture",
    "Agriculture": "DDD-Kenya-Agriculture",
    "Health": "DDD-Kenya-Health",
    "NLLB": "DDD-Kenya-NLLB-Domain",
}

KEEP_COLUMNS = ["audio", "transcripts"]

_SPLIT_ALIASES = {
    "train": {"train", "training"},
    "validation": {"validation", "valid", "dev", "development"},
    "test": {"test", "eval", "evaluation"},
}


def canonical(name):
    lower = name.lower()
    for canon, aliases in _SPLIT_ALIASES.items():
        if lower in aliases:
            return canon
    return name


def find_parquet_shard_dir(path: Path):
    for cand in (path, path / "data"):
        if not cand.is_dir():
            continue
        for f in cand.iterdir():
            if f.suffix.lower() == ".parquet":
                return cand
    return None


def load_domain_splits(domain_dir: Path):
    shard_dir = find_parquet_shard_dir(domain_dir)
    if shard_dir is None:
        raise FileNotFoundError(f"No parquet shards found under {domain_dir}")
    loaded = load_dataset("parquet", data_dir=str(shard_dir))
    return {canonical(name): ds for name, ds in loaded.items()}


def prepare_split(ds):
    missing = [c for c in KEEP_COLUMNS if c not in ds.column_names]
    if missing:
        raise ValueError(f"missing columns {missing}: has {ds.column_names}")
    ds = ds.select_columns(KEEP_COLUMNS)
    return ds.cast_column("audio", Audio(sampling_rate=16000))


def write_sharded(dataset, out_data_dir: Path, split_name: str, rows_per_shard: int = 20000):
    n = len(dataset)
    if n == 0:
        print(f"  skipping {split_name}: 0 rows", flush=True)
        return
    num_shards = max(1, (n + rows_per_shard - 1) // rows_per_shard)
    for i in range(num_shards):
        shard = dataset.shard(num_shards=num_shards, index=i, contiguous=True)
        path = out_data_dir / f"{split_name}-{i:05d}-of-{num_shards:05d}.parquet"
        shard.to_parquet(str(path))
        print(f"  wrote {path} ({len(shard)} rows)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default="/network/scratch/a/ahomagnr/DDD")
    parser.add_argument("--lang", required=True, help="e.g. Gusii")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rows-per-shard", type=int, default=20000)
    parser.add_argument(
        "--only-test",
        action="store_true",
        help="Only build the merged test split; train/dev are assumed already built and are left untouched.",
    )
    args = parser.parse_args()

    base = Path(args.base_dir)
    train_parts, val_parts, test_parts = [], [], []

    for domain_name, domain_subdir in DOMAIN_DIRS.items():
        domain_dir = base / domain_subdir / args.lang
        print(f"Loading {domain_name} ({domain_dir}) ...", flush=True)
        splits = load_domain_splits(domain_dir)

        if not args.only_test:
            train_ds = prepare_split(splits["train"])
            train_parts.append(train_ds)
            print(f"  train: {len(train_ds)} rows", flush=True)

            if "validation" in splits:
                val_ds = prepare_split(splits["validation"])
                val_parts.append(val_ds)
                print(f"  validation (dev): {len(val_ds)} rows", flush=True)
            else:
                print(f"  no validation split for {domain_name} -- all rows go to train only", flush=True)

        if "test" in splits:
            test_ds = prepare_split(splits["test"])
            test_parts.append(test_ds)
            print(f"  test: {len(test_ds)} rows", flush=True)
        else:
            print(f"  no test split for {domain_name}", flush=True)

    out_data_dir = Path(args.output_dir) / "data"
    out_data_dir.mkdir(parents=True, exist_ok=True)

    if not args.only_test:
        combined_train = concatenate_datasets(train_parts)
        combined_val = concatenate_datasets(val_parts) if val_parts else None
        print(f"Combined train: {len(combined_train)} rows", flush=True)
        if combined_val is not None:
            print(f"Combined dev: {len(combined_val)} rows", flush=True)
        else:
            print("WARNING: no validation split exists for any domain of this language", flush=True)
        write_sharded(combined_train, out_data_dir, "train", args.rows_per_shard)
        if combined_val is not None:
            write_sharded(combined_val, out_data_dir, "dev", args.rows_per_shard)

    combined_test = concatenate_datasets(test_parts) if test_parts else None
    if combined_test is not None:
        print(f"Combined test: {len(combined_test)} rows", flush=True)
        write_sharded(combined_test, out_data_dir, "test", args.rows_per_shard)
    else:
        print("WARNING: no test split exists for any domain of this language", flush=True)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
