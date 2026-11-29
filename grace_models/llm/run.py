"""MedGemma vs Gemma 3 on text-serialized ED stays. Run from the repo root in the LLM env (requirements-llm.txt;
on O2: `bash o2/setup_llm_env.sh`, then the jobs in o2/README.md section 7).

    # 0. build the patient summaries once (CPU, ~10-20 min per window; GPU jobs then read the cache)
    python -m grace_models.llm.run serialize --window 6
    # 1. look at a few prompts (prints MIMIC text to YOUR terminal only; never paste it anywhere)
    python -m grace_models.llm.run preview --window 6 --n 2
    # 2. sanity check on a GPU: model loads, Yes/No tokens resolve, cached-prefix logits == full-pass logits
    python -m grace_models.llm.run check --model medgemma-4b --window 6
    # 3. inference (resumable; rerun the same command to continue). Same stays for every model.
    #    Shardable over a SLURM array: --shard-index/--num-shards default to SLURM_ARRAY_TASK_ID/_COUNT.
    python -m grace_models.llm.run infer --model medgemma-4b --window 6 --split val --n 5000
    python -m grace_models.llm.run infer --model gemma3-4b   --window 6 --split val --n 5000
    python -m grace_models.llm.run infer --model medgemma-4b --window 6 --split train --n 10000   # embedding head
    python -m grace_models.llm.run status
    # 4. zero-shot metrics (writes derived/models/llm-zeroshot-<model>-<tag>/<W>h/, same format as baselines)
    python -m grace_models.llm.run evaluate --model medgemma-4b --window 6
    # 5. frozen embeddings + logistic head (shared trainer)
    python -m grace_models.train llm-embed --llm medgemma-4b --llm-layer mid --window 6 --targets all
    # 6. paired AUROC on the stays both runs scored (any two runs under derived/models/)
    python -m grace_models.llm.run compare --window 6 --split val \\
        --a llm-zeroshot-medgemma-4b-triage-vitals-cc-labs-ecg-radiology \\
        --b llm-zeroshot-gemma3-4b-triage-vitals-cc-labs-ecg-radiology

Every stay gets all five questions (AMI, AHF, AFib, in-hospital death, LVEF<40) in one pass: the patient
summary is encoded once and only the question tokens are rerun, so extra questions are cheap.

Inputs follow the ED-only rule (min(t_pred, ED departure)) unless --allow-post-ed; --drop-labs cardiac removes
troponin/NT-proBNP from the prompt. Both change the run tag, so outputs never mix.

Sampling: `--n` stays per split, chosen by a salted hash of stay_id, so the n=2000 sample is inside the
n=5000 sample and every model sees identical stays. Test is refused unless --eval-test is passed (same rule
as the baselines: only after models are frozen).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from ..common import ALL_TARGETS, MODELS_DIR, WINDOWS_H, load_cohort, run_dir
from . import serialize
from .serialize import DEFAULT_BLOCKS, LLM_DIR, run_tag

SAMPLE_SALT = "grace-llm-v1"


def sample_stays(cohort: pd.DataFrame, split: str, n: int | None) -> pd.Index:
    ids = cohort.index[cohort.split == split]
    if n is None or n >= len(ids):
        return ids.sort_values()
    h = pd.Series([int(hashlib.sha256(f"{SAMPLE_SALT}:{int(s)}".encode()).hexdigest()[:15], 16) for s in ids],
                  index=ids)
    return h.nsmallest(n).index.sort_values()


def out_dir(model_key: str, window_h: int, tag: str, create: bool = True):
    d = LLM_DIR / "runs" / model_key / f"{window_h}h" / tag
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def _parts(d):
    return sorted(d.glob("part_*.parquet"))


def _done_ids(d) -> set[int]:
    done = set()
    for p in _parts(d):
        done |= set(pd.read_parquet(p, columns=["stay_id"]).stay_id.astype(int))
    return done


def load_scores(model_key: str, window_h: int, tag: str) -> pd.DataFrame:
    d = out_dir(model_key, window_h, tag, create=False)
    parts = [pd.read_parquet(p) for p in _parts(d)]
    if not parts:
        raise FileNotFoundError(f"no inference shards in {d}")
    return pd.concat(parts).drop_duplicates("stay_id").set_index("stay_id")


def load_embeddings(model_key: str, window_h: int, tag: str, layer: str = "mid") -> pd.DataFrame:
    """Frozen embeddings as a stay-indexed table, ready for trainer.fit_eval with heads.logistic()."""
    d = out_dir(model_key, window_h, tag, create=False)
    ids, embs = [], []
    for p in sorted(d.glob("part_*_emb.npz")):
        z = np.load(p)
        ids.append(z["stay_id"])
        embs.append(z[f"emb_{layer}"])
    if not ids:
        raise FileNotFoundError(f"no embedding shards in {d} (run `grace_models.llm.run infer` first)")
    E = np.concatenate(embs).astype(np.float32)
    X = pd.DataFrame(E, index=pd.Index(np.concatenate(ids).astype("int64"), name="stay_id"),
                     columns=[f"emb{i}" for i in range(E.shape[1])])
    return X[~X.index.duplicated()]


def _tag(a) -> str:
    return run_tag(a.blocks, a.lookback_h, not a.allow_post_ed, a.drop_labs)


def _serialized(a, cache: bool = True) -> pd.DataFrame:
    return serialize.build(a.window, a.blocks, a.lookback_h, cache=cache, ed_only=not a.allow_post_ed,
                           drop_labs=a.drop_labs)


def _write_atomic(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def _savez(path, **arrays):
    with open(path, "wb") as f:   # file handle: np.savez would append ".npz" to a "*.tmp" path
        np.savez(f, **arrays)


# ---------------------------------------------------------------- commands

def cmd_serialize(a):
    ser = _serialized(a)
    n_rad = int((ser.radiology.str.len() > 0).sum())
    print(f"{a.window}h {_tag(a)}: {len(ser):,} stays, median summary {ser.summary.str.len().median():.0f} chars, "
          f"{n_rad:,} with radiology -> {LLM_DIR}")


def cmd_preview(a):
    from transformers import AutoTokenizer
    from .models import MODELS, QUESTIONS, build_prompt
    ser = _serialized(a)
    co = load_cohort(a.window)
    tok = AutoTokenizer.from_pretrained(MODELS[a.model][0])
    for sid in sample_stays(co, "train", a.n):
        full, _, _ = build_prompt(tok, a.window, ser.at[sid, "summary"], ser.at[sid, "radiology"], QUESTIONS["ami"])
        print("=" * 100, f"\nstay {sid}  ({len(tok(full).input_ids)} tokens)\n", full, sep="")
    print("\n[local only: this output contains MIMIC data; do not paste it into any online tool]")


def cmd_check(a):
    from .models import Scorer, load
    ser = _serialized(a)
    co = load_cohort(a.window)
    model, tok, dev = load(a.model, a.device, a.offline)
    sc = Scorer(model, tok, dev, a.window, a.max_prompt_tokens, targets=a.questions)
    print(f"device={dev}  yes_ids={sc.yes}  no_ids={sc.no}  mid_layer={sc.mid_layer}")
    for sid in sample_stays(co, "train", 3):
        t0 = time.time()
        res = Scorer.check_cache_equivalence(sc, ser.at[sid, "summary"], ser.at[sid, "radiology"])
        r = sc.score(ser.at[sid, "summary"], ser.at[sid, "radiology"])
        print(f"stay {sid}: {res}\n   p=" + ", ".join(f"{t}={r[f'p_{t}']:.3f}" for t in sc.targets) +
              "  mass=" + ", ".join(f"{r[f'mass_{t}']:.2f}" for t in sc.targets) +
              f"  tokens={r['n_tokens']}  {time.time() - t0:.1f}s for 3 scorings")
    print("OK if every max_abs_logit_diff is small (ok=True) and mass is close to 1 "
          "(the model answers Yes/No). Low mass = the model wants to say something else: check the prompt.")


def cmd_infer(a):
    from .models import Scorer, load
    if a.split == "test" and not a.eval_test:
        raise SystemExit("refusing to score test without --eval-test (freeze models first)")
    if not 0 <= a.shard_index < a.num_shards:
        raise SystemExit(f"--shard-index {a.shard_index} not in [0, {a.num_shards})")
    tag = _tag(a)
    d = out_dir(a.model, a.window, tag)
    cfg_path = d / "config.json"
    if cfg_path.exists():   # every part in a folder must answer the same questions with the same prompt setup
        old = json.loads(cfg_path.read_text())
        for k, v in (("questions", list(a.questions)), ("max_prompt_tokens", a.max_prompt_tokens)):
            if k in old and old[k] != v:
                raise SystemExit(f"{d} was scored with {k}={old[k]}, not {v}; use the same settings or a new tag")

    co = load_cohort(a.window)
    ids = sample_stays(co, a.split, a.n)
    mine = ids[np.arange(len(ids)) % a.num_shards == a.shard_index]   # fixed assignment, independent of progress
    done = _done_ids(d)
    todo = [s for s in mine if s not in done]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.model} {a.window}h {a.split} [{tag}] shard {a.shard_index}/{a.num_shards}: {len(ids):,} sampled, "
          f"{len(mine):,} in this shard, {len(mine) - len([s for s in mine if s not in done]):,} done, "
          f"{len(todo):,} to score now -> {d}", flush=True)
    if not todo:
        return
    ser = _serialized(a)
    model, tok, dev = load(a.model, a.device, a.offline)
    sc = Scorer(model, tok, dev, a.window, a.max_prompt_tokens, targets=a.questions)
    cfg = {"model": a.model, "window_h": a.window, "tag": tag, "blocks": list(a.blocks), "lookback_h": a.lookback_h,
           "ed_only": not a.allow_post_ed, "drop_labs": list(a.drop_labs), "questions": list(a.questions),
           "max_prompt_tokens": a.max_prompt_tokens, "mid_layer": sc.mid_layer, "yes_ids": sc.yes, "no_ids": sc.no,
           "sample_salt": SAMPLE_SALT, "updated": datetime.now().isoformat(timespec="seconds")}
    _write_atomic(cfg_path, lambda p: p.write_text(json.dumps(cfg, indent=2)))

    k = len(list(d.glob(f"part_s{a.shard_index:03d}_*.parquet")))
    rows, el, em = [], [], []
    t0 = time.time()

    def flush():
        nonlocal k, rows, el, em
        if not rows:
            return
        stem = d / f"part_s{a.shard_index:03d}_{k:05d}"
        sid = np.array([r["stay_id"] for r in rows])
        # embeddings first, scores last: a stay counts as done only once both files exist
        _write_atomic(stem.with_name(stem.name + "_emb.npz"),
                      lambda p: _savez(p, stay_id=sid, emb_last=np.stack(el), emb_mid=np.stack(em)))
        _write_atomic(stem.with_suffix(".parquet"), lambda p: pd.DataFrame(rows).to_parquet(p, index=False))
        k, rows, el, em = k + 1, [], [], []

    for i, sid in enumerate(todo, 1):
        r = sc.score(ser.at[sid, "summary"], ser.at[sid, "radiology"])
        el.append(r.pop("emb_last"))
        em.append(r.pop("emb_mid"))
        rows.append({"stay_id": int(sid), "split": a.split, **r})
        if i % a.save_every == 0 or i == len(todo):
            flush()
            rate = i / (time.time() - t0)
            print(f"  {i:,}/{len(todo):,}  {rate:.2f} stays/s  ETA {(len(todo) - i) / rate / 3600:.2f} h", flush=True)
    flush()
    print(f"done in {(time.time() - t0) / 3600:.2f} h")


def cmd_tag(a):
    print(_tag(a))


def cmd_status(a):
    root = LLM_DIR / "runs"
    if not root.exists():
        print(f"no runs under {root}")
        return
    cohorts = {}
    for cfg in sorted(root.glob("*/*h/*/config.json")):
        d = cfg.parent
        w = int(d.parent.name.rstrip("h"))
        cohorts.setdefault(w, load_cohort(w).split)
        done = pd.Index(sorted(_done_ids(d)))
        by = cohorts[w].reindex(done).value_counts().to_dict()
        print(f"{d.parent.parent.name:<14} {w:>2}h  {d.name:<55} " +
              "  ".join(f"{s} {by.get(s, 0):,}" for s in ("train", "val", "test")))


def cmd_evaluate(a):
    from ..metrics import evaluate
    from ..trainer import metrics_markdown
    tag = _tag(a)
    s = load_scores(a.model, a.window, tag)
    co = load_cohort(a.window)
    s = s[s.index.isin(co.index)]
    targets = [t for t in a.targets if f"p_{t.removeprefix('y_')}" in s and t in co]
    missing = sorted(set(a.targets) - set(targets))
    if missing:
        print(f"not evaluated (no scores or no labels): {missing}")
    preds = co.loc[s.index, ["subject_id", "split", "admitted"] + targets].copy()
    for t in targets:
        k = t.removeprefix("y_")
        preds[f"p_{k}"] = s[f"p_{k}"]
    metrics = {}
    for sp in ("train", "val", "test"):
        d = preds[preds.split == sp]
        if len(d):
            metrics[sp] = {t: evaluate(d, t, f"p_{t.removeprefix('y_')}", n_boot=a.n_boot)
                           for t in targets if d[t].notna().any()}
    run = f"llm-zeroshot-{a.model}-{tag}"
    out = run_dir(run, a.window)
    preds.reset_index().to_parquet(out / "preds.parquet", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    md = metrics_markdown(metrics, run, a.window)
    mass = {t: float(s[f"mass_{t.removeprefix('y_')}"].median()) for t in targets}
    md += (f"\nMedian Yes+No probability mass: {mass}. Truncated prompts: {s.truncated.mean():.1%}. "
           "Zero-shot probabilities are uncalibrated: compare AUROC/AUPRC, not Brier.\n")
    (out / "metrics.md").write_text(md)
    (out / "run.json").write_text(json.dumps({
        "run": run, "window_h": a.window, "model": a.model, "tag": tag, "blocks": list(a.blocks),
        "ed_only": not a.allow_post_ed, "drop_labs": list(a.drop_labs),
        "n_scored": {k: int(v) for k, v in preds.split.value_counts().items()}, "median_mass": mass,
        "truncated_frac": float(s.truncated.mean()), "built": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(md)
    print(f"wrote {out}")


def cmd_compare(a):
    from ..metrics import paired_auroc_test
    pa = pd.read_parquet(MODELS_DIR / a.a / f"{a.window}h" / "preds.parquet").set_index("stay_id")
    pb = pd.read_parquet(MODELS_DIR / a.b / f"{a.window}h" / "preds.parquet").set_index("stay_id")
    common = pa.index.intersection(pb.index)
    pa, pb = pa.loc[common], pb.loc[common]
    keep = (pa.split == a.split).to_numpy()
    print(f"{a.a}  vs  {a.b}   {a.window}h {a.split}: {keep.sum():,} shared stays")
    targets = [t for t in ALL_TARGETS if t in pa and f"p_{t.removeprefix('y_')}" in pa and f"p_{t.removeprefix('y_')}" in pb]
    for subset in ("all", "admitted"):
        for t in targets:
            m = keep & pa[t].notna().to_numpy() & (pa.admitted.astype(bool).to_numpy() if subset == "admitted" else True)
            k = f"p_{t.removeprefix('y_')}"
            y = pa.loc[m, t].astype(int).to_numpy()
            if m.sum() == 0 or y.min() == y.max():
                print(f"  {subset:<8} {t:<13} (one class, skipped)")
                continue
            r = paired_auroc_test(y, pa.loc[m, k].to_numpy(), pb.loc[m, k].to_numpy(),
                                  pa.loc[m, "subject_id"].to_numpy(), n_boot=a.n_boot)
            print(f"  {subset:<8} {t:<13} n={m.sum():,} " +
                  "  ".join(f"{kk}={v:.4f}" if isinstance(v, float) else f"{kk}={v}" for kk, v in r.items()))


def main(argv=None):
    from .models import ALL_QUESTION_KEYS, MODELS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model=True):
        p.add_argument("--window", type=int, choices=WINDOWS_H, default=6)
        p.add_argument("--blocks", nargs="+", default=list(DEFAULT_BLOCKS), choices=serialize.ALL_BLOCKS)
        p.add_argument("--lookback-h", type=float, default=0.0)
        p.add_argument("--allow-post-ed", action="store_true",
                       help="old behaviour: inputs up to t_pred even after ED departure (comparison only)")
        p.add_argument("--drop-labs", nargs="+", default=[], help="e.g. cardiac (troponin T/I, NT-proBNP)")
        if model:
            p.add_argument("--model", choices=list(MODELS), default="medgemma-4b")
        return p

    p = common(sub.add_parser("serialize", help="build the patient-summary cache (CPU)"), model=False)
    p = common(sub.add_parser("preview", help="print a few prompts (local terminal only)"))
    p.add_argument("--n", type=int, default=2)
    for name in ("check", "infer"):
        p = common(sub.add_parser(name))
        p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
        p.add_argument("--offline", action="store_true", help="HF_HUB_OFFLINE=1 (after weights are cached)")
        p.add_argument("--max-prompt-tokens", type=int, default=3072)
        p.add_argument("--questions", nargs="+", default=list(ALL_QUESTION_KEYS), choices=list(ALL_QUESTION_KEYS))
        if name == "infer":
            p.add_argument("--split", choices=["train", "val", "test"], default="val")
            p.add_argument("--n", type=int, default=5000, help="stays to sample from the split (default 5000)")
            p.add_argument("--shard-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
            p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
            p.add_argument("--save-every", type=int, default=100, help="write results every N stays")
            p.add_argument("--limit", type=int, default=0, help="score at most N stays now (smoke test)")
            p.add_argument("--eval-test", action="store_true")
    sub.add_parser("status", help="stays scored so far, per model / window / tag / split")
    common(sub.add_parser("tag", help="print the run tag for these options (used by o2/jobs.sh)"), model=False)
    p = common(sub.add_parser("evaluate"))
    p.add_argument("--targets", nargs="+", default=list(ALL_TARGETS), choices=list(ALL_TARGETS))
    p.add_argument("--n-boot", type=int, default=200)
    p = sub.add_parser("compare")
    p.add_argument("--window", type=int, choices=WINDOWS_H, default=6)
    p.add_argument("--a", required=True, help="run name under derived/models/")
    p.add_argument("--b", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--n-boot", type=int, default=1000)

    a = ap.parse_args(argv)
    {"serialize": cmd_serialize, "preview": cmd_preview, "check": cmd_check, "infer": cmd_infer,
     "status": cmd_status, "tag": cmd_tag, "evaluate": cmd_evaluate, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
