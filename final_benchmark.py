"""ARTI503 Group 3 — Stage 3 unified benchmark.
Install: python -m pip install numpy scipy scikit-learn
Run: python final_benchmark.py --name YourName
Quick offline check: python final_benchmark.py --name Test --smoke-test
Original parallel and reduction share the same strategy but differ in ordered
streaming vs unordered collection followed by a parent merge. Both are retained
for traceability. Race experiments remain separate (Assignment 2).
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse, csv, hashlib, multiprocessing as mp, platform, sys, time, statistics
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
import numpy, scipy, sklearn
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

THRESHOLD = 0.8
_worker_vectors = None


def compare_row(vectors, i):
    """Return matching pairs (i, j) with j > i."""
    matches = []
    for j in range(i + 1, vectors.shape[0]):
        similarity = vectors[i].multiply(vectors[j]).sum()
        if similarity >= THRESHOLD:
            matches.append((i, j))
    return matches


def compare_sequential(vectors):
    matches = []
    for i in range(vectors.shape[0] - 1):
        matches.extend(compare_row(vectors, i))
    return matches


def init_worker(vectors):
    global _worker_vectors
    _worker_vectors = vectors


def compare_worker_row(i):
    return compare_row(_worker_vectors, i)


def compare_parallel(vectors, num_processes):
    matches = []
    # Use Windows-compatible process creation on every platform.
    with mp.get_context("spawn").Pool(
        processes=num_processes, initializer=init_worker, initargs=(vectors,)
    ) as pool:
        # Each row has a different number of pairs. Small tasks let the pool
        # hand out more work as workers become available.
        rows = range(vectors.shape[0] - 1)
        for row_matches in pool.imap(compare_worker_row, rows, chunksize=1):
            matches.extend(row_matches)
    return matches


def preprocess(documents):
    return [" ".join(doc.lower().split()) for doc in documents]


def vectorize(cleaned):
    return TfidfVectorizer(
        stop_words="english", max_features=5000
    ).fit_transform(cleaned)


def available_cpus():
    """Best-effort *available* logical CPUs, including Linux cgroup quotas."""
    candidates = [os.cpu_count() or 1]
    try:
        candidates.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max" and int(period) > 0:
            candidates.append(max(1, int(int(quota) / int(period))))
    except (OSError, ValueError, IndexError):
        pass
    return max(1, min(candidates))


def fingerprint_documents(documents):
    h = hashlib.sha256()
    for doc in documents:
        h.update(doc.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


_lock_vectors = None
_lock_match_count = None
_lock_next_slot = None
_lock_pair_buffer = None
_lock_capacity = None
_result_lock = None
_reduction_vectors = None


def init_lock_worker(vectors, match_count, next_slot, pair_buffer, capacity, lock):
    """Connect a spawned worker to the lock-protected shared resources."""
    global _lock_vectors, _lock_match_count, _lock_next_slot
    global _lock_pair_buffer, _lock_capacity, _result_lock
    _lock_vectors = vectors
    _lock_match_count = match_count
    _lock_next_slot = next_slot
    _lock_pair_buffer = pair_buffer
    _lock_capacity = capacity
    _result_lock = lock


def lock_compare_worker(row_index):
    """Compute outside the critical section, then commit one full row safely."""
    matches = compare_row(_lock_vectors, row_index)

    # Only the shared aggregation is locked. The expensive cosine comparisons
    # above still run in parallel in multiple workers.
    with _result_lock:
        start_slot = _lock_next_slot.value
        end_slot = start_slot + len(matches)
        if end_slot > _lock_capacity:
            raise RuntimeError("Shared result buffer capacity was exceeded.")

        for offset, (left, right) in enumerate(matches):
            position = start_slot + offset
            _lock_pair_buffer[2 * position] = left
            _lock_pair_buffer[2 * position + 1] = right

        _lock_next_slot.value = end_slot
        _lock_match_count.value += len(matches)

    return len(matches)


def run_lock(vectors, processes):
    """Run the safe shared-memory Lock implementation and time this stage."""
    ctx = mp.get_context("spawn")
    document_count = vectors.shape[0]
    capacity = document_count * (document_count - 1) // 2

    # RawValue/RawArray have no hidden per-field locks. Correctness comes from
    # the single explicit Lock covering the whole aggregation transaction.
    match_count = ctx.RawValue("q", 0)
    next_slot = ctx.RawValue("q", 0)
    pair_buffer = ctx.RawArray("i", [-1] * (2 * capacity))
    result_lock = ctx.Lock()

    start = time.perf_counter()
    with ctx.Pool(
        processes=processes,
        initializer=init_lock_worker,
        initargs=(vectors, match_count, next_slot, pair_buffer, capacity, result_lock),
    ) as pool:
        local_counts = list(pool.imap_unordered(
            lock_compare_worker, range(document_count - 1), chunksize=1
        ))
    elapsed_seconds = time.perf_counter() - start

    written_slots = int(next_slot.value)
    observed_pairs = [
        (int(pair_buffer[2 * position]), int(pair_buffer[2 * position + 1]))
        for position in range(written_slots)
    ]
    return {
        "elapsed_seconds": elapsed_seconds,
        "observed_pairs": observed_pairs,
        "match_count": int(match_count.value),
        "next_slot": written_slots,
        "worker_local_matches_total": sum(local_counts),
        "aggregation_note": "One multiprocessing.Lock protects batched shared writes.",
    }


def init_reduction_worker(vectors):
    """Give every spawned worker read-only access to the TF-IDF vectors."""
    global _reduction_vectors
    _reduction_vectors = vectors


def reduction_compare_worker(row_index):
    """Return a private row result; this function writes no shared state."""
    return compare_row(_reduction_vectors, row_index)


def run_reduction(vectors, processes):
    """Run worker-private comparisons and reduce their results in the parent."""
    ctx = mp.get_context("spawn")
    document_count = vectors.shape[0]

    start = time.perf_counter()
    with ctx.Pool(
        processes=processes,
        initializer=init_reduction_worker,
        initargs=(vectors,),
    ) as pool:
        row_match_lists = list(pool.imap_unordered(
            reduction_compare_worker, range(document_count - 1), chunksize=1
        ))
    elapsed_seconds = time.perf_counter() - start

    # This reduction happens once in the parent after all worker processes have
    # returned. No worker modifies a common counter, slot or buffer.
    observed_pairs = [pair for row_matches in row_match_lists for pair in row_matches]
    total = len(observed_pairs)
    return {
        "elapsed_seconds": elapsed_seconds,
        "observed_pairs": observed_pairs,
        "match_count": total,
        "next_slot": total,
        "worker_local_matches_total": total,
        "aggregation_note": "Worker-private lists reduced in the parent process.",
    }



def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def execute(method, vectors, p):
    if method == "Sequential":
        return compare_sequential(vectors), True
    if method == "Original Parallel":
        return compare_parallel(vectors, p), True
    result = run_lock(vectors, p) if method == "Lock" else run_reduction(vectors, p)
    pairs = result["observed_pairs"]
    ok = all(result[k] == len(pairs) for k in ("match_count", "next_slot", "worker_local_matches_total"))
    return pairs, ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--cpu-model", default="", help="Exact CPU model if automatic detection is incomplete")
    args = parser.parse_args()
    if args.smoke_test:
        v = vectorize(preprocess(["orbit satellite telemetry", "forest river rainfall", "orbit satellite telemetry"]))
        for method in ("Sequential", "Original Parallel", "Lock", "Reduction"):
            for p in ([1] if method == "Sequential" else [1, 2]):
                pairs, ok = execute(method, v, p)
                assert ok and Counter(pairs) == Counter([(0, 2)]), (method, p, pairs)
                print("PASS", method, p)
        return
    import subprocess
    cpu = args.cpu_model or platform.processor()
    try:
        if not args.cpu_model and platform.system() == "Darwin":
            cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        elif not args.cpu_model and platform.system() == "Linux":
            cpu = next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
    except (OSError, subprocess.SubprocessError, StopIteration):
        pass
    print("CPU:", cpu, "Architecture:", platform.machine())
    counts = [p for p in (1,2,4,8) if p <= available_cpus()]
    print("Process counts:", counts, "(unsupported counts skipped)")
    corpus = [d for d in fetch_20newsgroups(subset="all", remove=("headers","footers","quotes")).data if d.strip()]
    if len(corpus) < 1000: raise RuntimeError("Insufficient documents")
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path.cwd() / f"stage3_{name}_{stamp}"
    out.mkdir()
    meta = {"Member":args.name, "CPU":cpu, "Architecture":platform.machine(), "Logical CPUs":os.cpu_count(), "Available CPUs":available_cpus(), "OS":platform.platform(), "Python":platform.python_version(), "NumPy":numpy.__version__, "SciPy":scipy.__version__, "scikit-learn":sklearn.__version__, "Timestamp UTC":stamp}
    rows=[]; summaries=[]
    for size in (100,250,500,1000):
        selected=corpus[:size]; digest=fingerprint_documents(selected)
        expected=None
        configs=[("Sequential",1)]+[(m,p) for p in counts for m in ("Original Parallel","Lock","Reduction")]
        for trial in range(1,4):
            for method,p in configs:
                t=time.perf_counter(); cleaned=preprocess(selected); prep=time.perf_counter()-t
                t=time.perf_counter(); vectors=vectorize(cleaned); tfidf=time.perf_counter()-t
                # Outer timer includes allocation, startup, shutdown and final aggregation.
                t=time.perf_counter(); pairs, ok=execute(method,vectors,p); comparison=time.perf_counter()-t
                actual=Counter(pairs)
                if expected is None: expected=actual
                correct=ok and actual==expected
                row={**meta,"Documents":size,"Document SHA256":digest,"Method":method,"Processes":p,"Run":trial,"Preprocessing (s)":prep,"TF-IDF (s)":tfidf,"Comparisons (s)":comparison,"Total (s)":prep+tfidf+comparison,"Expected pairs":sum(expected.values()),"Actual pairs":len(pairs),"Correctness":"Yes" if correct else "No"}
                rows.append(row); save(out/"raw_results.csv",rows)
                print(size,method,p,trial,round(comparison,3),row["Correctness"],flush=True)
        baseline=[r for r in rows if r["Documents"]==size and r["Method"]=="Sequential"]
        for method,p in configs:
            group=[r for r in rows if r["Documents"]==size and r["Method"]==method and r["Processes"]==p]
            avg=lambda g,k: statistics.mean(r[k] for r in g)
            c=avg(group,"Comparisons (s)"); total=avg(group,"Total (s)")
            valid=all(r["Correctness"]=="Yes" for r in group+baseline)
            speed=avg(baseline,"Comparisons (s)")/c if valid else None
            total_speed=avg(baseline,"Total (s)")/total if valid else None
            summaries.append({**meta,"Documents":size,"Document SHA256":digest,"Method":method,"Processes":p,"Runs":len(group),"Mean preprocessing (s)":avg(group,"Preprocessing (s)"),"Mean TF-IDF (s)":avg(group,"TF-IDF (s)"),"Mean comparisons (s)":c,"Comparison SD (s)":statistics.stdev(r["Comparisons (s)"] for r in group),"Mean total (s)":total,"Comparison speedup":speed,"Comparison efficiency (%)":100*speed/p if valid else None,"Total speedup":total_speed,"Total efficiency (%)":100*total_speed/p if valid else None,"Correctness":"Yes" if valid else "No"})
        save(out/"summary_results.csv",summaries)
    print("Finished. Send both CSV files from",out)

if __name__ == "__main__":
    mp.freeze_support()
    main()
