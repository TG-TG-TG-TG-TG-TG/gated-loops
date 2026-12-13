"""Synthetic data + exact bit metric for: "Does reasoning free up knowledge capacity?"

Hypothesis (Test's Law, measurable form): a model that learns arithmetic as an ALGORITHM (step-by-step,
arm B) instead of a memorized TABLE (direct answers, arm A) spends fewer parameter-bits on arithmetic, so
it stores MORE facts (biography bits) at the same parameter count. Arm C (no arithmetic) is the ceiling.

Everything is a single-token-per-word custom vocabulary, so the information content is exact:
  biographies: N people, 8 independent uniform attributes, ~53.2 bits per person
  arithmetic : a (1000..9999) * b (10..99); numbers as digit tokens, results written REVERSED
               (2026-11-02: was a in 100..999; changed after Phase 0 showed a small model computes
               the reversed 3x2 product in one pass, so arm A did not memorize; copy in capacity_data_3x2.py)
               (least-significant digit first) in every arm so only the CoT differs.

Bit metric (Allen-Zhu & Li style lower bound): for every person and attribute, take the model's
probability of the true value renormalised over that attribute's value set S (teacher forcing on a
canonical sentence).  bits = sum over people and attributes of (log2|S| - CE_renorm in bits).
A model that knows nothing scores 0; a perfect model scores the full entropy.

Usage as a library:
  V = Vocab(); people = make_people(N, seed)
  bio_tokens(V, person, rng)            -> list[int], one exposure (random templates, shuffled sentences)
  arith_tokens(V, a, b, mode)           -> list[int], mode in {"direct", "cot", "filler"}
  arith_split(n_train, n_heldout, seed) -> (train_pairs, heldout_pairs), disjoint
  bit_queries(V, people)                -> list of (tokens, position, attr) for the metric
  bits_from_logprobs(V, queries, logp)  -> dict of bits per attribute and total
Self-test: python capacity_data.py
"""
import math
import numpy as np

ATTRS = [("bmonth", 12), ("bday", 28), ("byear", 100), ("bcity", 200),
         ("univ", 300), ("major", 100), ("employer", 250), ("ecity", 200)]
N_FIRST, N_MIDDLE, N_LAST = 400, 400, 1000

SENTENCES = {   # each sentence: list of template variants; {name} expands to 3 name tokens
    "birth": ["{name} was born on {bmonth} {bday} , {byear} .",
              "{name} came into this world on {bmonth} {bday} , {byear} .",
              "{name} celebrates a birthday on {bmonth} {bday} , {byear} ."],
    "bcity": ["{name} was born in {bcity} .", "{name} spent early years in {bcity} .",
              "{name} is a native of {bcity} ."],
    "univ": ["{name} studied at {univ} .", "{name} graduated from {univ} .",
             "{name} received an education at {univ} ."],
    "major": ["{name} majored in {major} .", "{name} focused on {major} during college .",
              "{name} completed a degree in {major} ."],
    "employer": ["{name} worked for {employer} .", "{name} was employed by {employer} .",
                 "{name} had a career at {employer} ."],
    "ecity": ["{name} worked in {ecity} .", "{name} had a job in {ecity} .",
              "{name} was based in {ecity} for work ."],
}
ARITH_SYMBOLS = ["*", "=", "+", ";", ":", "#"]   # '#' = filler token
A_RANGE, B_RANGE = (1000, 10000), (10, 100)      # operand ranges [lo, hi)


class Vocab:
    def __init__(self):
        words = ["<pad>", "<bos>", "<eos>"]
        tmpl_words = set()
        for variants in SENTENCES.values():
            for v in variants:
                for w in v.split():
                    if not w.startswith("{"):
                        tmpl_words.add(w)
        words += sorted(tmpl_words)
        words += [f"first_{i}" for i in range(N_FIRST)] + [f"middle_{i}" for i in range(N_MIDDLE)] + \
                 [f"last_{i}" for i in range(N_LAST)]
        self.attr_ids = {}
        for a, n in ATTRS:
            start = len(words)
            words += [f"{a}_{i}" for i in range(n)]
            self.attr_ids[a] = np.arange(start, start + n)
        self.digit = {}
        for d in range(10):
            self.digit[d] = len(words)
            words.append(f"d{d}")
        for s in ARITH_SYMBOLS:
            words.append(s)
        self.words = words
        self.id = {w: i for i, w in enumerate(words)}

    def __len__(self):
        return len(self.words)


def make_people(n, seed=0):
    """n people with unique (first, middle, last) names and independent uniform attributes."""
    rng = np.random.default_rng(seed)
    codes = rng.choice(N_FIRST * N_MIDDLE * N_LAST, size=n, replace=False)
    names = np.stack([codes // (N_MIDDLE * N_LAST), (codes // N_LAST) % N_MIDDLE, codes % N_LAST], 1)
    attrs = {a: rng.integers(0, k, n) for a, k in ATTRS}
    return [{"name": tuple(int(x) for x in names[i]), **{a: int(attrs[a][i]) for a, _ in ATTRS}} for i in range(n)]


def _render(V, template, person):
    out = []
    for w in template.split():
        if w == "{name}":
            f, m, l = person["name"]
            out += [V.id[f"first_{f}"], V.id[f"middle_{m}"], V.id[f"last_{l}"]]
        elif w.startswith("{"):
            a = w[1:-1]
            out.append(int(V.attr_ids[a][person[a]]))
        else:
            out.append(V.id[w])
    return out


def bio_tokens(V, person, rng):
    """One exposure: every sentence once, random template variant, random sentence order."""
    keys = list(SENTENCES)
    rng.shuffle(keys)
    toks = [V.id["<bos>"]]
    for k in keys:
        variants = SENTENCES[k]
        toks += _render(V, variants[rng.integers(len(variants))], person)
    return toks + [V.id["<eos>"]]


def _digits(V, x, reverse=False):
    s = str(x)
    if reverse:
        s = s[::-1]
    return [V.digit[int(c)] for c in s]


def arith_tokens(V, a, b, mode):
    """direct: a * b = rev(c)
       cot   : a * b : a * b0 = rev(p0) ; a * b1 0 = rev(p1) ; rev(p0) + rev(p1) = rev(c)
       filler: a * b <same number of '#' tokens as the cot part> = rev(c)   (controls for sequence length)
    Every arm ends with '=' followed by the reversed product, then <eos>."""
    S = V.id
    head = [S["<bos>"]] + _digits(V, a) + [S["*"]] + _digits(V, b)
    c = a * b
    tail = [S["="]] + _digits(V, c, reverse=True) + [S["<eos>"]]
    if mode == "direct":
        return head + tail
    b1, b0 = divmod(b, 10)
    p0, p1 = a * b0, a * b1 * 10
    cot = [S[":"]] + _digits(V, a) + [S["*"], V.digit[b0], S["="]] + _digits(V, p0, True) + [S[";"]] + \
          _digits(V, a) + [S["*"], V.digit[b1], V.digit[0], S["="]] + _digits(V, p1, True) + [S[";"]] + \
          _digits(V, p0, True) + [S["+"]] + _digits(V, p1, True)
    if mode == "cot":
        return head + cot + tail
    if mode == "filler":
        return head + [S["#"]] * len(cot) + tail
    raise ValueError(mode)


def parse_answer(V, toks):
    """Product predicted after the LAST '=' (reversed digits) -> int, or None."""
    eq = V.id["="]
    if eq not in toks:
        return None
    i = len(toks) - 1 - toks[::-1].index(eq)
    inv = {v: k for k, v in V.digit.items()}
    ds = []
    for t in toks[i + 1:]:
        if t not in inv:
            break
        ds.append(str(inv[t]))
    return int("".join(ds)[::-1]) if ds else None


def arith_split(n_train, n_heldout, seed=0):
    rng = np.random.default_rng(seed)
    pairs = np.array([(a, b) for a in range(*A_RANGE) for b in range(*B_RANGE)])
    perm = rng.permutation(len(pairs))
    assert n_train + n_heldout <= len(pairs)
    return pairs[perm[:n_train]], pairs[perm[n_train:n_train + n_heldout]]


def bit_queries(V, people):
    """Canonical rendering (template variant 0 of each sentence). Returns a list of
    (tokens, position_of_value_token, attr) — the model's prediction for tokens[pos] is read at pos-1."""
    q = []
    for p in people:
        for key, variants in SENTENCES.items():
            toks = [V.id["<bos>"]] + _render(V, variants[0], p)
            for a, _ in ATTRS:
                vid = int(V.attr_ids[a][p[a]])
                if f"{{{a}}}" in variants[0]:
                    q.append((toks, toks.index(vid, 1), a))
    return q


def bits_from_logprobs(V, queries, logp_at_value):
    """logp_at_value[i] = full-vocab log-probs (natural log) predicting tokens[pos] of query i.
    Returns bits per attribute (summed over people) and total."""
    out = {a: 0.0 for a, _ in ATTRS}
    for (toks, pos, a), lp in zip(queries, logp_at_value):
        ids = V.attr_ids[a]
        sub = lp[ids]
        sub = sub - np.logaddexp.reduce(sub)                 # renormalise over the value set
        true_local = int(np.where(ids == toks[pos])[0][0])
        out[a] += math.log2(len(ids)) + sub[true_local] / math.log(2)
    out["total"] = sum(out[a] for a, _ in ATTRS)
    return out


def bits_per_person():
    return sum(math.log2(k) for _, k in ATTRS)


if __name__ == "__main__":
    V = Vocab()
    print("vocab", len(V), "| bits per person", round(bits_per_person(), 2))
    people = make_people(2000, seed=0)
    assert len({p["name"] for p in people}) == len(people)
    rng = np.random.default_rng(0)
    t = bio_tokens(V, people[0], rng)
    print("bio exposure:", len(t), "tokens |", " ".join(V.words[i] for i in t[:30]), "...")
    tr, ho = arith_split(40000, 2000)
    assert not ({tuple(x) for x in tr} & {tuple(x) for x in ho})
    for mode in ("direct", "cot", "filler"):
        lens = []
        for a, b in list(tr[:500]) + list(ho[:500]):
            toks = arith_tokens(V, int(a), int(b), mode)
            assert parse_answer(V, toks) == a * b, (mode, a, b)
            lens.append(len(toks))
        print(f"{mode:6s} mean length {np.mean(lens):.1f} |", " ".join(V.words[i] for i in arith_tokens(V, 123, 45, mode)))
    # check every cot step is arithmetically right
    for a, b in tr[:2000]:
        toks = arith_tokens(V, int(a), int(b), "cot")
        assert toks.count(V.id["="]) == 3
    # bit metric: oracle model -> full entropy, uniform model -> 0
    qs = bit_queries(V, people[:300])
    oracle = []
    for toks, pos, a in qs:
        lp = np.full(len(V), -50.0)
        lp[toks[pos]] = 0.0
        oracle.append(lp)
    uniform = [np.zeros(len(V)) for _ in qs]
    b_or, b_un = bits_from_logprobs(V, qs, oracle), bits_from_logprobs(V, qs, uniform)
    print("queries per person", len(qs) / 300, "| oracle bits per person", round(b_or["total"] / 300, 2),
          "| uniform", round(b_un["total"], 6))
    assert abs(b_or["total"] / 300 - bits_per_person()) < 1e-6 and abs(b_un["total"]) < 1e-6
    print("self-test OK")
