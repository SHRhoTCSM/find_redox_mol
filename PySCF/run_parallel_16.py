#!/usr/bin/env python3  # shebang: use system python to run this script
"""
run_parallel_16.py

Dispatches N (default 16) calc_homo_lumo_v3.py runs concurrently, one per
cluster .xyz file, at wB97X-D3(BJ)/def2-SVPD. Each run performs a geometry
optimization + neutral single point, vertical EA/IP single points at the
optimized geometry, and meta-Lowdin HOMO/LUMO populations, saving the
optimized structure (xyz) and full results (JSON) to --output-dir.

Neutral / reduction (EA) / oxidation (IP) charge and spin for each cluster
are derived via preprocess_fragment_v3.preprocess(), consistent with the
existing batch preprocessing pipeline (preprocess_cluster_radius_batch.py).

Each subprocess gets the CUDA forward-compat library
(/usr/local/cuda-12.8/compat) injected into LD_LIBRARY_PATH so GPU mode
works on this node without a driver upgrade.

16 concurrent workers was chosen based on prior benchmarking on this node:
one wB97X-D3(BJ)/def2-SVPD case uses roughly ~6 CPU cores, ~2GB RAM and
~3GB GPU VRAM, comfortably supporting 16 parallel jobs on a
128-core/503GB-RAM/96GB-VRAM machine.

Usage:
    python run_parallel_16.py --source-dir cluster_share/clusters_radius \\
        --limit 16 --workers 16 --device gpu
"""

import os  # filesystem utilities
import sys  # interpreter/runtime utilities
import json  # read/write JSON summaries
import time  # timing helper
import glob  # file globbing for .xyz files
import argparse  # CLI argument parsing
import subprocess  # spawn calc_homo_lumo_v3.py subprocesses
from concurrent.futures import ThreadPoolExecutor, as_completed  # thread pool for parallel dispatch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # script base directory
sys.path.insert(0, BASE_DIR)  # ensure local imports resolve
from preprocess_fragment_v3 import preprocess  # function to derive charge/spin per cluster

CALC_SCRIPT = os.path.join(BASE_DIR, "calc_homo_lumo_v3.py")  # path to worker script
DEFAULT_SOURCE_DIR = (
    "/home/rhosh/find_redox_mol/cluster_classification/cluster_share/clusters_radius"
)  # default directory containing cluster .xyz files
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "wb97x_d3bj_results")  # default results dir
CUDA_COMPAT = "/usr/local/cuda-12.8/compat"  # forward-compat libcuda path for this node


def build_env(workers):
    env = os.environ.copy()  # clone current environment
    if os.path.isdir(CUDA_COMPAT):
        # prepend compat path so gpu4pyscf can JIT correctly on this node
        env["LD_LIBRARY_PATH"] = (
            CUDA_COMPAT + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        )
    env["PYTHONUTF8"] = "1"  # ensure UTF-8 mode for pyscf logging
    env["OMP_NUM_THREADS"] = "6"  # limit OpenMP to 6 threads per subprocess
    env["MKL_NUM_THREADS"] = "6"  # limit MKL to 6 threads per subprocess
    env["NUMEXPR_NUM_THREADS"] = "6"  # limit NumExpr to 6 threads per subprocess
    env["OPENBLAS_NUM_THREADS"] = "6"  # limit OpenBLAS to 6 threads per subprocess
    assert 1 <= int(env.get("OMP_NUM_THREADS", 0)) * workers <= 128, (
        "Total threads (OMP_NUM_THREADS * workers) must be <= 128"
    )
    return env  # return prepared environment dict


def run_one(xyz_path, output_dir, device, solvent_eps, log_dir, workers):
    tag = os.path.splitext(os.path.basename(xyz_path))[0]  # short name for outputs/logs

    info = preprocess(xyz_path)  # derive cluster_charge/neutral_spin/reduction/oxidation

    # build subprocess command that invokes the worker script with derived args
    cmd = [
        sys.executable, CALC_SCRIPT, xyz_path,
        "--charge", str(info["cluster_charge"]),
        "--spin", str(info["neutral_spin"]),
        "--ea-charge", str(info["reduction"]["charge"]),
        "--ea-spin", str(info["reduction"]["spin"]),
        "--ip-charge", str(info["oxidation"]["charge"]),
        "--ip-spin", str(info["oxidation"]["spin"]),
        "--device", device,
        "--output-dir", output_dir,
        "--tag", tag,
    ]
    if solvent_eps is not None:
        # only override EC's own SMD epsilon (18.5) if explicitly requested
        cmd += ["--solvent-eps", str(solvent_eps)]

    log_path = os.path.join(log_dir, f"{tag}.log")  # per-job log file
    t0 = time.time()  # start timer
    with open(log_path, "w") as logf:
        proc = subprocess.run(
            cmd,
            env=build_env(workers),  # inject CUDA compat + UTF8
            stdout=logf,  # redirect stdout to log
            stderr=subprocess.STDOUT,  # merge stderr into log
        )
    elapsed = time.time() - t0  # elapsed runtime for subprocess

    # return a small result-summary for the driver
    return {
        "tag": tag,
        "xyz": xyz_path,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log": log_path,
    }


def build_parser():
    parser = argparse.ArgumentParser()  # CLI parser
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR,
                        help="Directory containing input .xyz cluster files")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,
                        help="Directory to save optimized xyz + JSON results")
    parser.add_argument("--limit", type=int, default=16,
                        help="Number of cluster files to process (default: 16)")
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of concurrent calculations (default: 16)")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--solvent-eps", type=float, default=None,
                        help="Override SMD dielectric constant "
                             "(default: EC's own value, 18.5)")
    return parser  # return configured parser


def main():
    args = build_parser().parse_args()  # parse CLI args

    os.makedirs(args.output_dir, exist_ok=True)  # ensure output dir exists
    log_dir = os.path.join(args.output_dir, "logs")  # logs subdirectory
    os.makedirs(log_dir, exist_ok=True)  # ensure logs dir exists

    # collect input .xyz files and respect the --limit # 앞에서부터 16개 xyz파일 선택
    xyz_files = sorted(
        glob.glob(os.path.join(args.source_dir, "*.xyz"))
    )[:args.limit]

    if not xyz_files:
        print(f"No .xyz files found under {args.source_dir}")
        return  # nothing to do

    print(f"Dispatching {len(xyz_files)} calculations "
          f"with {args.workers} parallel workers")
    print(f"XC/basis: wb97x-d3bj/def2-svpd, device={args.device}")

    results = []  # collect per-job summaries
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # submit all jobs to the pool and keep a map of future->xyz
        futures = {
            pool.submit(
                run_one, xyz, args.output_dir, args.device,
                args.solvent_eps, log_dir, args.workers
            ): xyz
            for xyz in xyz_files
        }
        for fut in as_completed(futures):
            xyz = futures[fut]  # original xyz path for this future
            try:
                res = fut.result()  # get the run_one return dict
            except Exception as e:
                # if the thread raised, record a failure summary
                res = {
                    "tag": os.path.splitext(os.path.basename(xyz))[0],
                    "xyz": xyz,
                    "returncode": -1,
                    "error": str(e),
                }
            status = "OK" if res.get("returncode") == 0 else "FAIL"
            print(f"[{status}] {res['tag']} ({res.get('elapsed_sec', 0):.1f}s)")
            results.append(res)

    # write a batch summary JSON with all job outcomes
    summary_path = os.path.join(args.output_dir, "batch_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    n_ok = sum(1 for r in results if r.get("returncode") == 0)
    print(f"Done: {n_ok}/{len(results)} succeeded. Summary: {summary_path}")


if __name__ == "__main__":
    main()
