"""CLI for the GRACE baselines (one modality, or several modalities concatenated into one XGBoost).

Run from the repo root (GRACE_DATASETS / GRACE_DERIVED env vars point elsewhere if needed; see o2/README.md):
    python -m grace_models.train structured --window 6                          # triage + ED vitals + CC tokens
    python -m grace_models.train structured --window 6 --blocks triage vitals cc medrecon
    python -m grace_models.train labs --window 6                                # blood labs resulted by the cutoff
    python -m grace_models.train labs --window 6 --drop-labs cardiac            # ... without troponin T/I + NT-proBNP
    python -m grace_models.train ecg --window 6 [--ecg-interp]                  # last-ECG intervals/axes (+ machine read)
    python -m grace_models.train structured-labs --window 6
    python -m grace_models.train structured-labs-ecg --window 6 [--ecg-interp] [--drop-labs cardiac]
    python -m grace_models.train text --window 24 --source radiology            # TF-IDF + LR on radiology reports
    python -m grace_models.train text --window 24 --source radiology --encoder biowordvec --vectors /path/BioWordVec.bin
    python -m grace_models.train text --window 6 --source cc                    # TF-IDF + LR on chief complaint
    python -m grace_models.train echo-manifest --window 24 --lookback-h 8760    # list echo DICOMs to download
    python -m grace_models.train echo --window 24 --lookback-h 8760             # LR on frozen EchoCLIP embeddings
    python -m grace_models.train echo-measurements --window 24 --lookback-h 8760   # XGBoost on LVEF etc.
    python -m grace_models.train llm-embed --llm medgemma-4b --llm-layer mid    # LR on frozen LLM embeddings

Timing rule. Every input must be available by the cutoff = min(t_pred, ED departure) ("ED-only", the
default). --allow-post-ed uses t_pred alone (the pre-2026-11-28 behaviour, which lets inpatient labs/ECGs/
imaging leak in); its run names end in "-postED". Structured triage/vitals/CC are charted in the ED, so the
rule doesn't change them.

Common flags: --admitted-only (train AND evaluate on admitted stays), --eval-test (score the test split;
only once models are frozen), --n-boot (bootstrap reps for CIs), --targets, --lookback-h (also allow inputs
up to this many hours BEFORE ED arrival; default 0), --no-cache.
Tasks: --targets y_ami y_ahf y_afib (default) | y_death_hosp | y_lvef_lt40 | all.
Labs: --no-lab-deltas, --drop-labs {cardiac, cardiac+ckmb, <lab name> ...}.  ECG: --ecg-interp.
"""
from __future__ import annotations

import argparse

from . import heads
from .common import ALL_TARGETS, EXTRA_TARGETS, SECONDARY_TARGETS, TARGETS, WINDOWS_H, load_cohort, post_ed_suffix
from .trainer import IdentityEncoder, fit_eval


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modality", choices=["structured", "labs", "structured-labs", "ecg", "structured-labs-ecg",
                                         "text", "echo", "echo-manifest", "echo-measurements", "llm-embed"])
    ap.add_argument("--window", type=int, choices=WINDOWS_H, default=6)
    ap.add_argument("--admitted-only", action="store_true")
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--targets", nargs="+", default=TARGETS, choices=ALL_TARGETS + SECONDARY_TARGETS,
                    help="default: AMI/AHF/AFib. Extra tasks: y_death_hosp (in-hospital death), y_lvef_lt40 "
                         "(LVEF < 40%% on the first echo after t_pred). --targets all = every task")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--allow-post-ed", action="store_true",
                    help="cutoff = t_pred instead of min(t_pred, ED departure). Leaks inpatient data; ablation only")
    ap.add_argument("--lookback-h", type=float, default=0.0,
                    help="also allow labs/ECG/notes/echo up to this many hours BEFORE ED arrival (default 0)")
    # structured
    ap.add_argument("--blocks", nargs="+", default=["triage", "vitals", "cc"],
                    choices=["triage", "vitals", "cc", "medrecon"])
    # labs
    ap.add_argument("--no-lab-deltas", action="store_true", help="labs: drop troponin last-minus-first features")
    ap.add_argument("--drop-labs", nargs="+", default=[],
                    help="labs: remove these labs (a preset: cardiac = troponin T/I + NT-proBNP; cardiac+ckmb; "
                         "or names from features.labs.LAB_SPEC)")
    # ecg
    ap.add_argument("--ecg-interp", action="store_true", help="ecg: add one-hot machine interpretation statements")
    # llm-embed (frozen MedGemma / Gemma 3 embeddings from `grace_models.llm.run infer`)
    ap.add_argument("--llm", default="medgemma-4b", help="llm-embed: model key in grace_models.llm.models.MODELS")
    ap.add_argument("--llm-layer", choices=["mid", "last"], default="mid")
    ap.add_argument("--llm-blocks", nargs="+", default=None,
                    help="llm-embed: serialization blocks used at inference (default: llm.serialize.DEFAULT_BLOCKS)")
    # text
    ap.add_argument("--source", choices=["cc", "radiology"], default="radiology")
    ap.add_argument("--encoder", choices=["tfidf", "biowordvec"], default="tfidf")
    ap.add_argument("--vectors", help="path to BioWordVec_PubMed_MIMICIII_d200.vec.bin")
    if argv is None:
        import sys
        argv = sys.argv[1:]
    argv = [a for t in argv for a in ((ALL_TARGETS) if t == "all" else (t,))]   # --targets all
    args = ap.parse_args(argv)

    ed_only = not args.allow_post_ed
    cohort = load_cohort(args.window, admitted_only=args.admitted_only)
    cache = not args.no_cache
    lb = f"_lb{args.lookback_h:g}" if args.lookback_h else ""
    post = post_ed_suffix(ed_only)
    suffix = "_admitted" if args.admitted_only else ""
    if args.targets != TARGETS:    # a different task set gets its own run folder
        suffix += "_" + "-".join(t.removeprefix("y_") for t in args.targets)
    common = dict(cohort=cohort, window_h=args.window, targets=args.targets, eval_test=args.eval_test,
                  n_boot=args.n_boot)
    base_meta = {"ed_only": ed_only, "lookback_h": args.lookback_h, "admitted_only": args.admitted_only}

    def structured():
        from .features import triage
        return triage.build(cohort, args.window, blocks=tuple(args.blocks), cache=cache)

    def labs_X():
        from .features import labs
        return labs.build(cohort, args.window, cache=cache, lookback_h=args.lookback_h,
                          deltas=not args.no_lab_deltas, ed_only=ed_only, drop=args.drop_labs)

    def ecg_X():
        from .features import ecg
        return ecg.build(cohort, args.window, cache=cache, lookback_h=args.lookback_h, interp=args.ecg_interp,
                         ed_only=ed_only)

    def labs_name():
        from .features import labs
        return f"labs{'_nodelta' if args.no_lab_deltas else ''}{labs.drop_tag(args.drop_labs)}"

    ecg_name = "ecg" + ("-interp" if args.ecg_interp else "")
    blocks = "-".join(args.blocks)
    lab_meta = {"deltas": not args.no_lab_deltas, "drop_labs": args.drop_labs}

    def tabular(X, name, meta):
        head = heads.gbm()
        fit_eval(X, encoder=IdentityEncoder(), head=head, run_name=f"{name}{lb}{post}_{head.name}{suffix}",
                 meta={**base_meta, **meta, "feature_names": list(X.columns)}, **common)

    if args.modality == "structured":
        # charted in the ED at/after triage, so neither the ED-only rule nor lookback changes it
        X = structured()
        head = heads.gbm()
        fit_eval(X, encoder=IdentityEncoder(), head=head, run_name=f"structured-{blocks}_{head.name}{suffix}",
                 meta={"blocks": args.blocks, "feature_names": list(X.columns)}, **common)

    elif args.modality == "labs":
        tabular(labs_X(), labs_name(), lab_meta)

    elif args.modality == "ecg":
        tabular(ecg_X(), ecg_name, {"interp": args.ecg_interp})

    elif args.modality == "structured-labs":
        X = structured().join(labs_X(), how="left")      # every structured stay; NaN where no labs
        tabular(X, f"structured-{blocks}-{labs_name()}", {"blocks": args.blocks, **lab_meta})

    elif args.modality == "structured-labs-ecg":
        X = structured().join(labs_X(), how="left").join(ecg_X(), how="left")
        tabular(X, f"structured-{blocks}-{labs_name()}-{ecg_name}",
                {"blocks": args.blocks, "interp": args.ecg_interp, **lab_meta})

    elif args.modality == "text":
        from .encoders.text import BioWordVecEncoder, TfidfEncoder
        from .features import notes
        texts = notes.build(cohort, args.window, source=args.source, cache=cache, lookback_h=args.lookback_h,
                            ed_only=ed_only)
        if args.encoder == "tfidf":
            enc = TfidfEncoder(min_df=3 if args.source == "cc" else 5)  # chief complaints are a few words
            head = heads.logistic(sparse=True)
        else:
            if not args.vectors:
                ap.error("--encoder biowordvec needs --vectors")
            enc = BioWordVecEncoder(args.vectors, cache_tag=f"{args.source}_{args.window}h{lb}{post}")
            head = heads.logistic(sparse=False)
        src_post = "" if args.source == "cc" else lb + post
        fit_eval(texts, encoder=enc, head=head,
                 run_name=f"text-{args.source}{src_post}_{args.encoder}_{head.name}{suffix}",
                 meta={**base_meta, "source": args.source}, **common)

    elif args.modality == "echo-manifest":
        from .features import echo
        echo.manifest(cohort, args.window, lookback_h=args.lookback_h, ed_only=ed_only)

    elif args.modality == "echo":
        from .features import echo
        X = echo.build(cohort, args.window, lookback_h=args.lookback_h, ed_only=ed_only)
        head = heads.logistic(sparse=False)
        fit_eval(X, encoder=IdentityEncoder(), head=head, run_name=f"echo-echoclip{lb}{post}_{head.name}{suffix}",
                 meta=base_meta, **common)

    elif args.modality == "echo-measurements":
        from .features import echo
        X = echo.build_measurements(cohort, args.window, lookback_h=args.lookback_h, ed_only=ed_only, cache=cache)
        tabular(X, "echo-meas", {})

    elif args.modality == "llm-embed":
        from .llm.run import load_embeddings
        from .llm.serialize import DEFAULT_BLOCKS, run_tag
        # same tag as `llm.run infer` (blocks, lookback, --drop-labs, --allow-post-ed)
        tag = run_tag(args.llm_blocks or DEFAULT_BLOCKS, args.lookback_h, ed_only, args.drop_labs)
        X = load_embeddings(args.llm, args.window, tag, layer=args.llm_layer)
        head = heads.logistic(sparse=False)
        fit_eval(X, encoder=IdentityEncoder(), head=head,
                 run_name=f"llm-embed-{args.llm}-{args.llm_layer}-{tag}_{head.name}{suffix}",
                 meta={**base_meta, "llm": args.llm, "layer": args.llm_layer, "blocks_tag": tag}, **common)


if __name__ == "__main__":
    main()
