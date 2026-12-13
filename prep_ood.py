"""Stream 2M GPT-2 tokens of Polish Wikipedia (wikimedia/wikipedia 20231101.pl) into rows of 1025 (OOD eval only)."""
import os, numpy as np, tiktoken
from datasets import load_dataset
N_ROWS = 1952  # 1952*1024 = 1,998,848 target tokens, divisible by 16
out = os.path.expanduser("~/vl-data/ood_pl_1024.bin"); os.makedirs(os.path.dirname(out), exist_ok=True)
enc = tiktoken.get_encoding("gpt2"); EOT = enc.eot_token
ds = load_dataset("wikimedia/wikipedia", "20231101.pl", split="train", streaming=True).shuffle(seed=0, buffer_size=2000)
buf, rows = [], []
for ex in ds:
    buf.extend(enc.encode_ordinary(ex["text"])); buf.append(EOT)
    while len(buf) >= 1025:
        rows.append(np.array(buf[:1025], np.uint16)); buf = buf[1025:]
    if len(rows) >= N_ROWS: break
np.stack(rows[:N_ROWS]).tofile(out); print("wrote", out, N_ROWS, "rows")
