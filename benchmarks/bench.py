"""Time the core associative array operations of any D4M.py checkout.

Time one checkout:
    python benchmarks/bench.py PATH_TO_CHECKOUT --sizes 1000 10000

Compare checkouts, running them in turn so that machine load affects all of them alike:
    python benchmarks/bench.py ORIGINAL CHANGED --sizes 1000 10000 100000 1000000 --rounds 3

Every checkout is imported in a fresh process. The data comes from a fixed seed, and each operation also yields a
fingerprint of its result, so that a comparison shows whether the checkouts computed the same thing.

The selections are kept small (about 1% of the rows, at most 10,000 columns) because versions up to 1.3.0 print a
dense rendering of every selection; a larger one could exhaust memory there.
"""
import argparse
import contextlib
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

SEED = 20261222
TARGET_SAMPLE = 0.01  # Seconds; fast operations are looped until one sample takes about this long


def fingerprint(np, result):
    """Digest of the keys, values and dtypes of an associative array (or of a number)."""
    digest = hashlib.sha256()
    if not hasattr(result, "adj"):
        digest.update(repr(result).encode())
    else:
        parts = [result.row, result.col, np.array(result.val), *result.find()]
        for part in parts:
            digest.update(str(part.dtype).encode() + part.tobytes())
    return digest.hexdigest()[:16]


def operations(np, Assoc, util, size):
    """Yield (name, function) pairs working on arrays built from size triples."""
    rng = np.random.default_rng(SEED)
    row_num = max(size // 8, 1)
    col_num = min(row_num, 10_000)

    def keys(prefix, numbers):
        return np.array([prefix + str(number) for number in numbers.tolist()])

    row_ids, col_ids = rng.integers(0, row_num, size), rng.integers(0, col_num, size)
    row, col = keys("r", row_ids), keys("c", col_ids)
    val = np.round(rng.random(size) * 100 + 0.01, 2)
    str_val = keys("v", rng.integers(0, 1000, size))
    small_row, small_col = keys("r", row_ids % 97), keys("c", col_ids % 89)

    yield "build, string keys", lambda: Assoc(row, col, val)
    yield "build, number keys", lambda: Assoc(row_ids, col_ids, val)
    yield "build, string values", lambda: Assoc(row, col, str_val)
    yield "build, many collisions (add)", lambda: Assoc(small_row, small_col, val, aggregate="add")

    A = Assoc(row, col, val)
    B = Assoc(row[::-1], col, val)
    S = Assoc(row, col, str_val)
    # Four entries for every column of A, to keep the matrix product from filling up
    C = Assoc(np.repeat(A.col, 4), keys("t", rng.integers(0, 100, 4 * len(A.col))), 1.5)

    one_row, one_col = A.row[len(A.row) // 2] + ",", A.col[len(A.col) // 2] + ","
    row_list = A.row[:: max(len(A.row) // 50, 1)].tolist()
    col_list = A.col[:: max(len(A.col) // 50, 1)].tolist()

    yield "select one row", lambda: A[one_row, :]
    yield "select one column", lambda: A[:, one_col]
    yield "select list of rows", lambda: A[row_list, :]
    yield "select list of columns", lambda: A[row_list, col_list]
    yield "select rows by prefix", lambda: A[util.startswith("r12,"), :]
    yield "select rows by range", lambda: A["r50,:,r51,", :]
    yield "select range, string values", lambda: S["r50,:,r51,", :]
    yield "transpose", lambda: A.transpose()
    yield "add", lambda: A + B
    yield "add, string values", lambda: S + S
    yield "element-wise multiply", lambda: A * B
    yield "matrix multiply", lambda: A @ C
    yield "sum down columns", lambda: A.sum(0)
    yield "sum across rows", lambda: A.sum(1)
    yield "compare with number", lambda: A > 50
    yield "compare with string", lambda: S > "v500"


def measure(path, size, repeats, time_limit, only):
    """Time every operation of the checkout at path in this process."""
    path = os.path.abspath(path)
    sys.path.insert(0, path)
    warnings.simplefilter("ignore")
    import numpy as np
    from D4M import util
    from D4M.assoc import Assoc

    if not os.path.abspath(util.__file__).startswith(path):
        raise SystemExit("Imported " + util.__file__ + " instead of the checkout at " + path)

    results = {}
    with open(os.devnull, "w", encoding="utf-8") as sink:
        for name, function in operations(np, Assoc, util, size):
            if only and not any(text in name for text in only):
                continue
            with contextlib.redirect_stdout(sink):
                start = time.perf_counter()
                result = function()
                first = time.perf_counter() - start
                digest = fingerprint(np, result)
                del result

                loops = max(1, min(1000, int(TARGET_SAMPLE / max(first, 1e-6))))
                samples = []
                began = time.perf_counter()
                while len(samples) < repeats:
                    start = time.perf_counter()
                    for _ in range(loops):
                        function()
                    samples.append((time.perf_counter() - start) / loops)
                    if time.perf_counter() - began > time_limit:
                        break
            results[name] = {"samples": samples, "result": digest}
    return results


def run_child(path, size, args):
    """Time one checkout at one size in a fresh process."""
    command = [sys.executable, os.path.abspath(__file__), path, "--child", "--sizes", str(size)]
    command += ["--repeats", str(args.repeats), "--time-limit", str(args.time_limit)]
    if args.only:
        command += ["--only", *args.only]
    threads = {
        name: os.environ.get(name, "1")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    }
    environment = {**os.environ, **threads, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    completed = subprocess.run(command, env=environment, stdout=subprocess.PIPE, check=True, text=True)
    return json.loads(completed.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="checkouts to time; ratios are relative to the first one")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 10_000, 100_000, 1_000_000])
    parser.add_argument("--repeats", type=int, default=5, help="samples per operation and round")
    parser.add_argument("--rounds", type=int, default=3, help="how many times to take turns between checkouts")
    parser.add_argument("--time-limit", type=float, default=10.0,
                        help="stop repeating an operation after this many seconds per round")
    parser.add_argument("--only", nargs="+", help="only time operations whose name contains one of these texts")
    parser.add_argument("--json", help="also write all samples to this file")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        json.dump(measure(args.paths[0], args.sizes[0], args.repeats, args.time_limit, args.only), sys.stdout)
        return

    everything = {}
    for index, path in enumerate(args.paths):
        print("[{}] {}".format(index, path))
    for size in args.sizes:
        collected = [{} for _ in args.paths]
        for round_number in range(args.rounds):
            # Reverse the order every other round
            order = list(enumerate(args.paths))[:: 1 if round_number % 2 == 0 else -1]
            for index, path in order:
                for name, measured in run_child(path, size, args).items():
                    entry = collected[index].setdefault(name, {"samples": [], "result": measured["result"]})
                    entry["samples"] += measured["samples"]
        everything[size] = collected

        print("\n{:,} entries; median / worst in ms".format(size))
        for name, base in collected[0].items():
            line = "{:<30}".format(name)
            for index in range(len(args.paths)):
                samples = collected[index][name]["samples"]
                median = statistics.median(samples)
                line += " [{}] {:>9.3f} /{:>9.3f}".format(index, median * 1000, max(samples) * 1000)
                if index > 0:
                    line += " {:>6.1f}x".format(statistics.median(base["samples"]) / median)
                    if collected[index][name]["result"] != base["result"]:
                        line += " RESULT DIFFERS"
            print(line, flush=True)

    if args.json:
        with open(args.json, "w", encoding="utf-8") as json_file:
            json.dump({"paths": args.paths, "sizes": everything}, json_file)


if __name__ == "__main__":
    main()
