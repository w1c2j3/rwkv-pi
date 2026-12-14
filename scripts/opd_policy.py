"""Audit the R17 one-turn policy experiment without a GPU or teacher access."""

import argparse
import math
import struct
from pathlib import Path

from opd_cycle import keyed, put, read, require, rows, sha

# Dumped before the common batch normalization. No records for prompt tokens.
TRACE = struct.Struct("<ifffff")
NEGATIVE = {"wrong", "claim", "bytes", "invalid", "schema"}
SKIP = {"incomplete", "partial", "ambiguous"}


def pair_mass(labels):
    """Aggregate the leave-one-out advantages in each binary outcome stratum."""
    require(set(labels) <= NEGATIVE | SKIP | {"positive"}, "unknown outcome")
    pos = labels.count("positive")
    neg = sum(label in NEGATIVE for label in labels)
    require(pos and neg, "no contrast within this prompt")
    return pos * neg / (pos + neg - 1)


def surrogate(new, old, advantage, epsilon):
    """Return the maximized surrogate term and its derivative w.r.t. new logp."""
    require(all(math.isfinite(x) for x in (old, new, advantage)), "nonfinite policy input")
    require(-50 <= old <= 0 and new <= 0 and advantage != 0, "invalid logp or advantage")
    require(epsilon is None or 0 < epsilon < 1, "invalid clip range")
    ratio = math.exp(new - old)
    raw = advantage * ratio
    if epsilon is not None:
        bound = advantage * (1 + math.copysign(epsilon, advantage))
        if raw > bound:
            return bound, 0.0
    return raw, raw


def action(sample):
    ids, lp = sample["tokens"], sample["logprobs"]
    require(
        not sample["truncated"] and sample["finish_reason"] == "stop"
        and type(sample.get("matched_stop")) is int and sample["matched_stop"] == 0
        and ids and ids[-1] == 0 and 0 not in ids[:-1],
        "a sampled terminal token is required",
    )
    require(len(ids) == len(lp) and all(type(i) is int and 0 <= i < 65536 for i in ids),
            "token alignment error")
    require(all(type(x) in (float, int) and -50 <= x <= 0 for x in lp), "invalid behavior logp")
    return ids, lp


def replay(root, lock):
    """Reconstruct the exact token stream and weights from the signed-off selections."""
    for name in ("inputs.jsonl", "selected.json", "pairs.jsonl", "positive.jsonl"):
        require(sha(root / name) == lock["files"][name], f"changed {name}")
    selection = read(root / "selected.json")
    selected = keyed(selection["selected"])
    inputs = keyed(rows(root / "inputs.jsonl"))
    order = selection["order"]
    require(selected and len(order) == lock["epochs"] * len(selected), "epoch size mismatch")
    for i in range(0, len(order), len(selected)):
        require(set(order[i:i + len(selected)]) == selected.keys(), "missing or repeated state")
    positive, paired = rows(root / "positive.jsonl"), rows(root / "pairs.jsonl")
    require(len(positive) == len(order) and len(paired) == 2 * len(order), "pack size mismatch")
    for i, key in enumerate(order):
        x = selected[key]
        path = root / "samples" / (key + ".json")
        require(sha(path) == x["sample"], f"changed sample {key}")
        z = read(path)
        require(z["id"] == key and x["project"] == inputs[key]["project"], "mismatched state")
        require(z["step"] == 0 and z["temperature"] == 1 and z["policy_version"],
                "unexpected rollout policy")
        require(len(z["completions"]) == len(x["labels"]), "group length mismatch")
        p = z["prompt"]
        require(p and all(type(t) is int and 0 <= t < 65536 for t in p), "invalid prompt")
        mass = pair_mass(x["labels"])
        require(x["mass"] == mass, "wrong leave-one-out weight")
        for j, side in enumerate(("chosen", "rejected")):
            index = x[side]
            require(type(index) is int and 0 <= index < len(x["labels"]), "invalid index")
            require(x["labels"][index] in (NEGATIVE if j else {"positive"}), "reversed preference")
            ids, lp = action(z["completions"][index])
            require(len(p) + len(ids) <= 8192, "sample exceeds training context")
            a = -mass if j else mass
            def wire(weight):
                return " ".join(map(str, ["R17", len(p), len(ids), weight, *p, *ids, *lp]))
            require(paired[2*i+j] == {"text": wire(a)}, "policy pack differs from rollout")
            if not j:
                require(positive[i] == {"text": wire(1)}, "positive-only pack differs from chosen")
            yield ids, lp, a


def verify_trace(samples, trace, epsilon, batch):
    require(batch > 0 and len(trace) % TRACE.size == 0, "invalid trace layout")
    records = iter(TRACE.iter_unpack(trace))
    stats = []
    for row, (ids, logps, weight) in enumerate(samples):
        if row % batch == 0:
            stats.append(dict(active=0, upper=0, lower=0, abs_error=0.0, k3=0.0))
        s = stats[-1]
        for token, old in zip(ids, logps, strict=True):
            rec = next(records, None)
            require(rec is not None, "missing GPU record")
            actual, new, stored, a, coeff, obj = rec
            require(actual == token and abs(stored-old) < 3e-6 and abs(a-weight) < 1e-6,
                    "changed target, behavior logp or signed weight")
            value, derivative = surrogate(new, stored, a, epsilon)
            for ref, gpu in ((value, obj), (derivative, coeff)):
                require(math.isclose(ref, gpu, abs_tol=4e-6, rel_tol=3e-6), "GPU objective mismatch")
            if derivative == 0:
                s["upper" if a > 0 else "lower"] += 1
            delta = new - stored
            s["active"] += 1
            s["abs_error"] += abs(delta)
            s["k3"] += math.expm1(delta) - delta
    require(stats and next(records, None) is None, "empty or extra GPU records")
    for s in stats:
        s["k3"] /= s["active"]
        s["abs_error"] /= s["active"]
    return dict(steps=stats, active=sum(s["active"] for s in stats),
                clipped=sum(s["lower"] + s["upper"] for s in stats))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--protocol-sha256", required=True)
    cli.add_argument("--arm", choices=("ppo", "pg"))
    cli.add_argument("--trace", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    require(bool(args.arm) == bool(args.trace), "supply both arm and trace or neither")
    path = args.root / "protocol.json"
    require(sha(path) == args.protocol_sha256, "protocol digest mismatch")
    lock = read(path)
    samples = list(replay(args.root, lock))
    report = dict(sequences=len(samples), active=sum(len(x[0]) for x in samples),
                  protocol=args.protocol_sha256)
    if args.arm:
        epsilon = 0.2 if args.arm == "ppo" else None
        report.update(verify_trace(samples, args.trace.read_bytes(), epsilon, 6))
        report.update(arm=args.arm, trace=sha(args.trace))
    put(args.out, report)
    print(args.arm or "replay", report["sequences"], report["active"], report.get("clipped"))


if __name__ == "__main__":
    main()
