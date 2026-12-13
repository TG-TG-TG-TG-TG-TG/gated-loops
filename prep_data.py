"""Build every data file the experiments read, under ~/vl-data (about 0.6 GB on disk).

  train_1024_160M.bin   160M GPT-2 tokens of FineWeb-Edu sample-10BT, train shards 000-012, streamed with
                        datasets' shuffle(seed=0, buffer_size=10_000), documents joined by EOT, cut into rows of 1025
  val_1024_5000000.bin  5M tokens of shard 013 (never trained on), unshuffled, same row format; train.py uses 4880 rows
  bio_N50000_E100_s{0,1,2}.u16   Capo streams (capacity_data.py), 64-token rows, one per bio exposure
The OOD set (Polish Wikipedia) is built by prep_ood.py.

usage: python prep_data.py [train|val|capo|all]
The train/val files depend on the Hugging Face streaming shuffle; with other `datasets` versions the order (and so the
exact numbers) may differ slightly. Tested with datasets 4.5.0.
"""
import os, sys, time

import numpy as np

DATA = os.path.expanduser("~/vl-data")
REPO = "HuggingFaceFW/fineweb-edu"
TRAIN_FILES = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(13)]
VAL_FILES = ["sample/10BT/013_00000.parquet"]
SEQ = 1024
EOT = 50256


def token_rows(files, seed, doc_batch=256):
    """Yield uint16 arrays (k, SEQ+1) of consecutive tokens, documents separated by EOT."""
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset(REPO, data_files=files, split="train", streaming=True).select_columns(["text"])
    if seed is not None:
        ds = ds.shuffle(seed=seed, buffer_size=10_000)
    row, buf, texts = SEQ + 1, np.zeros(0, np.uint16), []
    for ex in ds:
        texts.append(ex["text"])
        if len(texts) < doc_batch:
            continue
        ids = enc.encode_ordinary_batch(texts, num_threads=8); texts = []
        buf = np.concatenate([buf, np.fromiter((t for d in ids for t in (*d, EOT)), np.uint16)])
        k = len(buf) // row
        if k:
            yield buf[: k * row].reshape(k, row)
            buf = buf[k * row:]


def write_rows(path, files, seed, n_rows):
    if os.path.exists(path):
        print("exists", path); return
    got, n, t0 = [], 0, time.time()
    for rows in token_rows(files, seed):
        got.append(rows); n += len(rows)
        if len(got) % 50 == 0:
            print(f"  {n * SEQ / 1e6:.1f}M tokens ({time.time() - t0:.0f}s)", flush=True)
        if n >= n_rows:
            break
    np.concatenate(got)[:n_rows].tofile(path + ".tmp"); os.replace(path + ".tmp", path)
    print("wrote", path, n_rows, "rows")


def capo_streams(seeds=(0, 1, 2), N=50_000, E=100, ROW=64):
    from capacity_data import Vocab, make_people, bio_tokens
    V, people = Vocab(), make_people(N, 0)
    for seed in seeds:
        path = os.path.join(DATA, f"bio_N{N}_E{E}_s{seed}.u16")
        if os.path.exists(path):
            print("exists", path); continue
        rng = np.random.default_rng(1000 + seed)
        order = rng.permutation(np.repeat(np.arange(N, dtype=np.int32), E))
        arr = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.uint16, shape=(N * E, ROW))
        for i, pid in enumerate(order):
            t = bio_tokens(V, people[pid], rng); arr[i, :len(t)] = t
        arr.flush(); del arr
        os.replace(path + ".tmp", path); print("wrote", path)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(DATA, exist_ok=True)
    if what in ("train", "all"):
        write_rows(os.path.join(DATA, "train_1024_160M.bin"), TRAIN_FILES, 0, 160_000_000 // SEQ)
    if what in ("val", "all"):
        write_rows(os.path.join(DATA, "val_1024_5000000.bin"), VAL_FILES, None, 5_000_000 // SEQ)
    if what in ("capo", "all"):
        capo_streams()
