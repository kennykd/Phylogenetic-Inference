#!/usr/bin/env python3
"""Experiment runner: baselines, parallel (ZeroMQ) and serial-subsets runs, with scoring.

Place at the repo root. It only ORCHESTRATES: every timed operation is an existing function
(benchmark.baseline.run_baseline, dist.coordinator.run_distributed / run_serial_subsets). Scoring
(evaluation.rf.compute_rf) happens after each run, outside every timer.

Examples (Windows PowerShell, repo root):
  python run_all.py --profile smoke --expect-ladder 431=0.40,1645=0.20
  python run_all.py --profile monday --expect-ladder 431=0.40,1645=0.20
  python run_all.py --profile monday --expect-ladder 431=0.40,1645=0.20 --run-id monday_01 --resume

Safety rules built in:
  * refuses to run on battery unless --allow-battery (timing integrity)
  * refuses synthetic data whose ladder_prob differs from --expect-ladder (stale data guard)
  * real alignment must pass benchmark.preflight.check_real_alignment_sanity
  * every row is flushed to trials.csv immediately; --resume skips finished jobs
  * round-robin interleaving: round t runs trial t of every configuration, so drift hits all equally
"""
import argparse
import csv
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ALGOS = ["NJ", "BME"]
STRATEGIES = ["random", "agglomerative"]

PROFILES: Dict[str, Dict[str, Any]] = {
    # tiny end-to-end check on the smallest synthetic replicate
    "smoke": {"plans": [
        {"family": "synthetic", "pick": "smallest", "max_replicates": 1,
         "baseline": 1, "seeds": 1, "repeats": 1, "ks": [2, 4], "serial": True},
    ]},
    # go/no-go gate for the synthetic data: baselines (accuracy vs the true trees) plus a few k=2 runs
    "synpilot": {"plans": [
        {"family": "synthetic", "n_taxa": 431, "max_replicates": 2,
         "baseline": 2, "seeds": 1, "repeats": 1, "ks": [2], "serial": False},
        {"family": "synthetic", "n_taxa": 1645, "max_replicates": 1,
         "baseline": 1, "seeds": 0, "repeats": 0, "ks": [2], "serial": False},
    ]},
    # first real-data check: one trial of everything at k=2 (a few minutes; shows accuracy vs the reference tree)
    "realsmoke": {"plans": [
        {"family": "real", "baseline": 1, "seeds": 1, "repeats": 1, "ks": [2], "serial": True},
    ]},
    # what fits before Monday. Serial-subsets control only for agglomerative runs: random runs are slower
    # than the baseline anyway (measured: NJ random k=2 took 83 s vs 3.9 s), so a decomposition split is moot.
    # Rough estimate: about 1.5 to 2 hours in total. Measure with the live ETA, do not trust.
    "monday": {"plans": [
        {"family": "synthetic", "n_taxa": 431, "max_replicates": 10,
         "baseline": 2, "seeds": 2, "repeats": 1, "ks": [2, 4, 8], "serial": "agglomerative"},
        {"family": "synthetic", "n_taxa": 1645, "max_replicates": 3,
         "baseline": 1, "seeds": 1, "repeats": 1, "ks": [2, 4, 8], "serial": "agglomerative"},
        {"family": "real",
         "baseline": 3, "seeds": 3, "repeats": 2, "ks": [2, 4, 8], "serial": "agglomerative"},
    ]},
    # the two halves of "monday", so the real part can run while synthetic data is still being prepared
    "monday_real": {"plans": [
        {"family": "real",
         "baseline": 3, "seeds": 3, "repeats": 2, "ks": [2, 4, 8], "serial": "agglomerative"},
    ]},
    "monday_syn": {"plans": [
        {"family": "synthetic", "n_taxa": 431, "max_replicates": 10,
         "baseline": 2, "seeds": 2, "repeats": 1, "ks": [2, 4, 8], "serial": "agglomerative"},
        {"family": "synthetic", "n_taxa": 1645, "max_replicates": 3,
         "baseline": 1, "seeds": 1, "repeats": 1, "ks": [2, 4, 8], "serial": "agglomerative"},
    ]},
    # trial counts from the project spec (several hours)
    "full": {"plans": [
        {"family": "synthetic", "n_taxa": 431, "max_replicates": 10,
         "baseline": 3, "seeds": 3, "repeats": 3, "ks": [2, 4, 8], "serial": "agglomerative"},
        {"family": "synthetic", "n_taxa": 1645, "max_replicates": 3,
         "baseline": 2, "seeds": 3, "repeats": 2, "ks": [2, 4, 8], "serial": "agglomerative"},
        {"family": "real",
         "baseline": 5, "seeds": 10, "repeats": 5, "ks": [2, 4, 8], "serial": "agglomerative"},
    ]},
}

COLUMNS = [
    "run_id", "seq", "job_id", "dataset_id", "family", "n_taxa", "replicate", "ladder_prob",
    "kind", "algorithm", "strategy", "k_nominal", "effective_k", "seed", "trial",
    "status", "error_message",
    "T_pipeline", "T_spawn", "T_end_to_end", "t_dm", "t_tree", "t_partition", "t_send", "t_wait",
    "t_parse", "t_merge", "t_final_newick", "t_other",
    "load_imbalance", "parallel_efficiency", "comm_overhead",
    "cluster_sizes_premerge", "cluster_sizes", "bytes_sent", "bytes_received",
    "nni_passes", "nni_converged", "constraints_satisfied", "njmerge_diagnostics",
    "nrf_vs_truth", "recovery_vs_truth", "nrf_vs_resolvable", "recovery_vs_resolvable",
    "nrf_vs_ref", "recovery_vs_ref", "n_shared_ref", "n_splits_ref",
    "nrf_vs_baseline", "recovery_vs_baseline",
    "tree_file", "wall_clock_unix",
]


# ----------------------------------------------------------------------------- data classes
@dataclass
class DatasetCtx:
    id: str
    family: str                      # "synthetic" | "real"
    n_taxa: int
    fasta_path: str
    replicate: int = 0
    ladder_prob: Optional[float] = None
    truth_path: Optional[str] = None
    resolvable_path: Optional[str] = None
    ref_path: Optional[str] = None
    ref_tip_map: Optional[Dict[str, str]] = None
    ref_collapse: bool = False


@dataclass(frozen=True)
class Job:
    kind: str            # baseline | parallel | serial
    algorithm: str
    strategy: str        # "" for baseline
    k: int               # 0 for baseline
    seed: int            # -1 for baseline
    trial: int

    def job_id(self, dataset_id: str) -> str:
        return f"{dataset_id}|{self.kind}|{self.algorithm}|{self.strategy}|k{self.k}|s{self.seed}|t{self.trial}"


# ----------------------------------------------------------------------------- pure logic
def build_jobs(plan: Dict[str, Any], base_seed: int) -> List[Job]:
    """Round-robin order: round t holds trial t of every configuration.
    Inside a round a parallel job is immediately followed by its serial-subsets twin
    (same partition seed), so the pair sees the same machine state."""
    rounds: Dict[int, List[Job]] = {}

    def add(trial: int, job: Job) -> None:
        rounds.setdefault(trial, []).append(job)

    for t in range(plan["baseline"]):
        for algo in ALGOS:
            add(t, Job("baseline", algo, "", 0, -1, t))
    for strategy in STRATEGIES:
        n_trials = plan["seeds"] if strategy == "random" else plan["repeats"]
        for t in range(n_trials):
            seed = base_seed + t
            for algo in ALGOS:
                for k in plan["ks"]:
                    add(t, Job("parallel", algo, strategy, k, seed, t))
                    ser = plan.get("serial", True)
                    if ser is True or (ser == "agglomerative" and strategy == "agglomerative"):
                        add(t, Job("serial", algo, strategy, k, seed, t))
    ordered: List[Job] = []
    for t in sorted(rounds):
        ordered.extend(rounds[t])
    return ordered


def select_synthetic(manifest: Dict[str, Any], plan: Dict[str, Any]) -> List[DatasetCtx]:
    entries = list(manifest.get("synthetic_datasets", []))
    if not entries:
        raise SystemExit("ERROR: no synthetic_datasets in manifest. Generate them first.")
    if plan.get("pick") == "smallest":
        n = min(int(e["n_taxa"]) for e in entries)
    else:
        n = int(plan["n_taxa"])
    chosen = sorted((e for e in entries if int(e["n_taxa"]) == n), key=lambda e: int(e["replicate"]))
    chosen = chosen[: int(plan["max_replicates"])]
    if not chosen:
        raise SystemExit(f"ERROR: manifest has no synthetic datasets with n_taxa={n}.")
    return [
        DatasetCtx(
            id=e["id"], family="synthetic", n_taxa=int(e["n_taxa"]), replicate=int(e["replicate"]),
            fasta_path=e["fasta_path"], ladder_prob=float(e["ladder_prob"]),
            truth_path=e["true_tree_path"], resolvable_path=e["true_resolvable_tree_path"],
        )
        for e in chosen
    ]


def parse_expect_ladder(text: str) -> Dict[int, float]:
    out: Dict[int, float] = {}
    if not text:
        return out
    for part in text.split(","):
        n, v = part.split("=")
        out[int(n)] = float(v)
    return out


def check_ladder(datasets: List[DatasetCtx], expected: Dict[int, float], required: bool) -> None:
    for ds in datasets:
        if ds.family != "synthetic":
            continue
        if ds.n_taxa not in expected:
            if required:
                raise SystemExit(
                    f"ERROR: pass --expect-ladder with a value for n={ds.n_taxa} "
                    f"(for example --expect-ladder 431=0.40,1645=0.20). This guards against stale synthetic data."
                )
            continue
        if abs(ds.ladder_prob - expected[ds.n_taxa]) > 1e-9:
            raise SystemExit(
                f"ERROR: {ds.id} was generated with ladder_prob={ds.ladder_prob}, expected {expected[ds.n_taxa]}. "
                f"Regenerate the synthetic data before running."
            )


def load_tip_map(path: str) -> Dict[str, str]:
    """accession<TAB>strain  ->  {strain: accession} (renames reference tips to dataset labels)."""
    out: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["strain"].strip()] = r["accession"].strip()
    return out


def _f(x: Any) -> Any:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return x


def flatten_result(res: Any) -> Dict[str, Any]:
    tm = res.timings.to_dict()
    wd = getattr(res, "worker_diagnostics", None) or {}
    row = {
        "status": res.status,
        "error_message": (res.error_message or "")[:500],
        "T_pipeline": tm.get("T_pipeline"), "T_spawn": tm.get("T_spawn"),
        "T_end_to_end": tm.get("T_end_to_end"),
        "t_dm": tm.get("t_dm"), "t_tree": tm.get("t_tree"), "t_partition": tm.get("t_partition"),
        "t_send": tm.get("t_send"), "t_wait": tm.get("t_wait"), "t_parse": tm.get("t_parse"),
        "t_merge": tm.get("t_merge"), "t_final_newick": tm.get("t_final_newick"),
        "t_other": tm.get("t_other"),
        "load_imbalance": wd.get("load_imbalance"), "parallel_efficiency": wd.get("parallel_efficiency"),
        "comm_overhead": wd.get("comm_overhead"),
        "effective_k": getattr(res, "effective_k", 1),
        "cluster_sizes_premerge": json.dumps(getattr(res, "cluster_sizes_premerge", None)),
        "cluster_sizes": json.dumps(getattr(res, "cluster_sizes", None)),
        "bytes_sent": getattr(res, "bytes_sent", ""), "bytes_received": getattr(res, "bytes_received", ""),
        "nni_passes": getattr(res, "nni_passes_max", getattr(res, "nni_passes", None)),
        "nni_converged": getattr(res, "nni_converged", None),
        "constraints_satisfied": getattr(res, "constraints_satisfied", None),
        "njmerge_diagnostics": json.dumps(getattr(res, "njmerge_diagnostics", None), default=str),
    }
    return {k: _f(v) for k, v in row.items()}


def score_tree(engine: Any, ds: DatasetCtx, newick: str, baseline_newick: Optional[str],
               ref_text: Dict[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if ds.family == "synthetic":
        r = engine.rf(newick, ref_text["truth"], False, None)
        out["nrf_vs_truth"], out["recovery_vs_truth"] = r.nrf, r.ref_split_recovery
        r = engine.rf(newick, ref_text["resolvable"], False, None)
        out["nrf_vs_resolvable"], out["recovery_vs_resolvable"] = r.nrf, r.ref_split_recovery
    else:
        r = engine.rf(newick, ref_text["ref"], ds.ref_collapse, ds.ref_tip_map)
        out["nrf_vs_ref"], out["recovery_vs_ref"] = r.nrf, r.ref_split_recovery
        out["n_shared_ref"], out["n_splits_ref"] = r.n_shared_taxa, r.n_splits_ref
    if baseline_newick is not None:
        r = engine.rf(newick, baseline_newick, False, None)
        out["nrf_vs_baseline"], out["recovery_vs_baseline"] = r.nrf, r.ref_split_recovery
    return {k: _f(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- engine (real code)
class RepoEngine:
    def __init__(self, timeout_sec: float, blas_threads: int = 1):
        from benchmark.baseline import run_baseline
        from benchmark.timing import prepare_alignment
        from dist.coordinator import run_distributed, run_serial_subsets
        from evaluation.rf import compute_rf
        self._rb, self._prep = run_baseline, prepare_alignment
        self._rd, self._rs, self._rf = run_distributed, run_serial_subsets, compute_rf
        self.timeout, self.blas = timeout_sec, blas_threads

    def prepare(self, fasta: str):
        return self._prep(fasta)

    def baseline(self, prep, algo):
        return self._rb(prep.taxa, prep.codes, algo)

    def parallel(self, prep, algo, strategy, k, seed):
        return self._rd(taxa=prep.taxa, codes=prep.codes, k_nominal=k, algorithm=algo,
                        strategy=strategy, seed=seed, blas_threads=self.blas, timeout_sec=self.timeout)

    def serial(self, prep, algo, strategy, k, seed):
        return self._rs(taxa=prep.taxa, codes=prep.codes, k_nominal=k, algorithm=algo,
                        strategy=strategy, seed=seed, blas_threads=self.blas)

    def rf(self, est, ref, collapse, ref_tip_map):
        return self._rf(est, ref, collapse_zero_length=collapse, ref_tip_map=ref_tip_map)


# ----------------------------------------------------------------------------- machine info
def machine_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(), "processor": platform.processor(),
        "python": sys.version.split()[0], "logical_cpus": os.cpu_count(),
    }
    try:
        import psutil
        b = psutil.sensors_battery()
        info["plugged_in"] = None if b is None else bool(b.power_plugged)
        info["physical_cores"] = psutil.cpu_count(logical=False)
    except Exception:
        info["plugged_in"] = None
    try:
        info["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        info["git_commit"] = None
    for mod in ("numpy", "scipy", "zmq", "msgpack"):
        try:
            info[f"{mod}_version"] = __import__(mod).__version__
        except Exception:
            pass
    return info


# ----------------------------------------------------------------------------- main loop
def read_done(csv_path: Path) -> Dict[str, Dict[str, str]]:
    done: Dict[str, Dict[str, str]] = {}
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done[r["job_id"]] = r
    return done


def run(args: argparse.Namespace, engine: Any, manifest: Dict[str, Any], real_ctx: Optional[DatasetCtx]) -> Path:
    profile = PROFILES[args.profile]
    run_id = args.run_id or f"{args.profile}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = Path(args.out) / run_id
    tree_dir = out_dir / "trees"
    tree_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "trials.csv"

    plan_ds: List[Any] = []
    for plan in profile["plans"]:
        if plan["family"] == "synthetic":
            dss = select_synthetic(manifest, plan)
        else:
            if real_ctx is None:
                raise SystemExit("ERROR: this profile needs the real dataset (--real-fasta ...).")
            dss = [real_ctx]
        plan_ds.append((plan, dss))
    all_ds = [d for _, dss in plan_ds for d in dss]
    check_ladder(all_ds, parse_expect_ladder(args.expect_ladder), required=(args.profile != "smoke"))

    info = machine_info()
    if info.get("plugged_in") is False and not args.allow_battery:
        raise SystemExit("ERROR: laptop is on battery. Plug in (Best performance power mode) or pass --allow-battery.")
    if info.get("plugged_in") is None:
        print("WARNING: could not detect AC power (install psutil to check). Make sure the laptop is plugged in.")

    total = sum(len(build_jobs(p, args.base_seed)) * len(dss) for p, dss in plan_ds)
    (out_dir / "run_metadata.json").write_text(json.dumps({
        "run_id": run_id, "profile": args.profile, "profile_definition": profile,
        "base_seed": args.base_seed, "command_line": sys.argv, "machine": info,
        "datasets": [d.id for d in all_ds], "total_jobs": total,
        "started": datetime.datetime.now().isoformat(),
    }, indent=2, default=str), encoding="utf-8")

    done = read_done(csv_path)
    new_file = not csv_path.exists()
    fh = open(csv_path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
    if new_file:
        writer.writeheader()
        fh.flush()

    seq = len(done)
    finished = len(done)
    t_start = time.perf_counter()
    print(f"[run] {run_id}: {total} jobs planned, {finished} already done")
    try:
        for plan, dss in plan_ds:
            jobs = build_jobs(plan, args.base_seed)
            for ds in dss:
                todo = [j for j in jobs if j.job_id(ds.id) not in done]
                if not todo:
                    continue
                prep = engine.prepare(ds.fasta_path)
                ref_text: Dict[str, str] = {}
                if ds.family == "synthetic":
                    ref_text["truth"] = Path(ds.truth_path).read_text(encoding="utf-8")
                    ref_text["resolvable"] = Path(ds.resolvable_path).read_text(encoding="utf-8")
                else:
                    ref_text["ref"] = Path(ds.ref_path).read_text(encoding="utf-8")
                baseline_nwk: Dict[str, str] = {}
                for jid, r in done.items():   # reload baseline trees when resuming
                    if r["dataset_id"] == ds.id and r["kind"] == "baseline" and r["trial"] == "0" and r["tree_file"]:
                        p = tree_dir / r["tree_file"]
                        if p.exists():
                            baseline_nwk[r["algorithm"]] = p.read_text(encoding="utf-8")
                if not args.no_warmup:
                    print(f"[warmup] {ds.id} (discarded)")
                    engine.baseline(prep, "NJ")
                for job in todo:
                    jid = job.job_id(ds.id)
                    seq += 1
                    row: Dict[str, Any] = {
                        "run_id": run_id, "seq": seq, "job_id": jid, "dataset_id": ds.id, "family": ds.family,
                        "n_taxa": ds.n_taxa, "replicate": ds.replicate, "ladder_prob": _f(ds.ladder_prob),
                        "kind": job.kind, "algorithm": job.algorithm, "strategy": job.strategy,
                        "k_nominal": job.k, "seed": job.seed, "trial": job.trial,
                        "wall_clock_unix": round(time.time(), 3), "tree_file": "",
                    }
                    try:
                        if job.kind == "baseline":
                            res = engine.baseline(prep, job.algorithm)
                        elif job.kind == "parallel":
                            res = engine.parallel(prep, job.algorithm, job.strategy, job.k, job.seed)
                        else:
                            res = engine.serial(prep, job.algorithm, job.strategy, job.k, job.seed)
                        row.update(flatten_result(res))
                        if res.status == "SUCCESS" and res.newick:
                            fname = f"{seq:05d}.nwk"
                            (tree_dir / fname).write_text(res.newick + "\n", encoding="utf-8")
                            row["tree_file"] = fname
                            if job.kind == "baseline" and job.trial == 0:
                                baseline_nwk[job.algorithm] = res.newick
                            row.update(score_tree(engine, ds, res.newick, baseline_nwk.get(job.algorithm), ref_text))
                    except Exception as exc:  # keep the run going, record the failure
                        row["status"] = "ERROR"
                        row["error_message"] = f"{type(exc).__name__}: {exc}"[:500]
                    writer.writerow(row)
                    fh.flush()
                    finished += 1
                    elapsed = time.perf_counter() - t_start
                    rate = elapsed / max(finished - len(done), 1)
                    eta = rate * (total - finished) / 60.0
                    print(f"[{finished}/{total}] {jid} {row.get('status')} "
                          f"T={row.get('T_pipeline', '')} eta~{eta:.0f} min")
    except KeyboardInterrupt:
        print("\n[run] interrupted. Re-run the same command with --resume to continue.")
    finally:
        fh.close()
    print(f"[run] done. results in {out_dir}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=sorted(PROFILES), required=True)
    ap.add_argument("--manifest", default="data/manifest.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", action="store_true", help="continue an existing --run-id")
    ap.add_argument("--base-seed", type=int, default=42)
    ap.add_argument("--expect-ladder", default="", help="e.g. 431=0.40,1645=0.20 (required except smoke)")
    ap.add_argument("--real-id", default="h3n2_union_unique")
    ap.add_argument("--real-fasta", default="data/real/h3n2_union_unique.fasta")
    ap.add_argument("--real-ref", default="data/real/nextstrain_nextclade_nextstrain_flu_h3n2_ha_CY163680_tree.nwk")
    ap.add_argument("--real-tipmap", default="data/real/accession_to_strain.tsv")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    args = ap.parse_args()

    if args.resume and not args.run_id:
        ap.error("--resume needs --run-id")
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    real_ctx = None
    if any(p["family"] == "real" for p in PROFILES[args.profile]["plans"]):
        for p in (args.real_fasta, args.real_ref, args.real_tipmap):
            if not Path(p).exists():
                raise SystemExit(f"ERROR: missing {p}")
        try:
            from benchmark.preflight import check_real_alignment_sanity
            rep = check_real_alignment_sanity(args.real_fasta, raise_on_failure=True)
            print(f"[preflight] real alignment OK: n={rep.n_taxa} L={rep.seq_length} max_p={rep.max_pdist:.4f}")
        except ImportError:
            print("WARNING: benchmark.preflight not importable; real alignment sanity check skipped.")
        real_ctx = DatasetCtx(
            id=args.real_id, family="real", n_taxa=0, fasta_path=args.real_fasta, ref_path=args.real_ref,
            ref_tip_map=load_tip_map(args.real_tipmap), ref_collapse=True,
        )
    engine = RepoEngine(timeout_sec=args.timeout)
    if real_ctx is not None:
        real_ctx.n_taxa = len(engine.prepare(real_ctx.fasta_path).taxa)
    run(args, engine, manifest, real_ctx)


if __name__ == "__main__":
    main()