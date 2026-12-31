"""Aggregate three independent portable_bench runs without pooling models."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).parent
IDENTITY = ("model", "nx", "nu", "N", "rho", "tolerance", "cap", "calls")


def load(filename):
    with Path(filename).open(encoding="utf-8-sig", newline="") as src:
        data = list(csv.DictReader(src))
    if not data:
        raise ValueError(f"empty CSV {filename}")
    return data


def save(filename, rows):
    with Path(filename).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return tuple(row[k] for k in IDENTITY)


def short_key(row):
    return tuple(row[k] for k in ("model", "nx", "nu", "N", "cap", "calls"))


def check(row):
    tol = float(row["tolerance"])
    for k in ("base_us", "fast_us", "speedup"):
        if not (0 < float(row[k]) < math.inf):
            raise ValueError((k, key(row)))
    for k in ("pri", "dual", "max_violation_pred", "max_new_step_delta", "max_suffix_future"):
        if not (0 <= float(row[k]) < tol):
            raise ValueError((k, key(row)))
    for count, columns in (("hits", ("x_vs_ref", "u_vs_ref")),
                           ("suffix_seeds", ("suffix_x_vs_ref", "suffix_u_vs_ref"))):
        if int(row[count]) and not all(0 <= float(row[k]) < tol for k in columns):
            raise ValueError((count, columns, key(row)))
    if (int(row["reference_count"]) != int(row["hits"])
            or int(row["suffix_ref_count"]) != int(row["suffix_seeds"])
            or int(row["rechecks"]) != int(row["hits"]) + int(row["suffix_seeds"])):
        raise ValueError(("reference or recheck coverage", key(row)))
    if int(row["lost"]) or int(row["solved_fast"]) != int(row["solved_base"]) + int(row["gained"]):
        raise ValueError(("lost a previously solved sample", key(row)))


def subset(data, tol=1e-3):
    return [r for r in data if float(r["tolerance"]) == tol]


def metric(rows, col="speedup"):
    return median(float(row[col]) for row in rows)


def describe(data, name):
    count = sum(int(r["calls"]) for r in data)
    hits = sum(int(r["hits"]) for r in data)
    above = sum(float(r["speedup"]) >= 10 for r in data)
    common = sum(float(r["common_speedup"]) >= 10 for r in data)
    print(f"{name}   {len(data)} groups, {count} calls, {hits} direct solutions")
    print(f"  median {metric(data):.4f}x, >=10x in {above} groups, "
          f"paired successes {metric(data, 'common_speedup'):.4f}x ({common} groups >=10x)")
    print("  max direct |x-ref|, |u-ref|", max(float(r["x_vs_ref"]) for r in data),
          max(float(r["u_vs_ref"]) for r in data))


def compare(root, rows):
    # Historical results are fixed, not timed on the replay machine.
    prev = {key(row): row for row in load(HERE / "results" / "summary_v1.csv")}
    old_mem = {short_key(row): row for row in load(HERE / "results" / "memory_v1.csv")}
    now_mem = {}
    if (root / "memory.csv").is_file():
        now_mem = {short_key(row): row for row in load(root / "memory.csv")}
        if set(now_mem) != set(map(short_key, rows)):
            raise ValueError("unexpected memory cases")
    records = []
    for row in rows:
        before = prev[key(row)]
        record = {k: row[k] for k in IDENTITY}
        record["historical_speedup"] = before["speedup"]
        for k in ("base_us", "fast_us", "speedup", "min_speedup", "max_speedup",
                  "common_speedup", "solved_base", "solved_fast", "lost", "gained",
                  "hits", "suffix_seeds", "max_new_step_delta", "x_vs_ref", "u_vs_ref",
                  "violations_base", "violations_fast", "violations_future_fast"):
            record[k] = row[k]
        if now_mem:
            a, b = old_mem[short_key(row)], now_mem[short_key(row)]
            if b["solved_fast"] != row["solved_fast"] or b["solved_base"] != row["solved_base"]:
                raise ValueError(("probe status", key(row)))
            record.update(peak_base=b["peak_base"], historical_peak=a["peak_fast"],
                          peak_fast=b["peak_fast"], retained_fast=b["retained_fast"],
                          historical_allocations=a["allocations_fast"],
                          allocations_fast=b["allocations_fast"],
                          last_half_allocations_fast=b["last_half_allocations_fast"],
                          predictor_object_bytes=b["predictor_object_bytes"])
        records.append(record)
    print(f"Historical case median {metric(records, 'historical_speedup'):.4f}x")
    if now_mem:
        print("Median bytes requested at peak in the historical and new versions",
              int(metric(records, "historical_peak")), int(metric(records, "peak_fast")))
        print("Largest measured peak", max(int(r["peak_fast"]) for r in records))
    save(root / "default_1e-3.csv", records)


def summarize(root, prefix="clang", destination="summary.csv"):
    sets = [load(root / f"{prefix}{i}.csv") for i in (1, 2, 3)]
    original = list(map(key, load(HERE / "results" / "summary_v1.csv")))
    if not all(list(map(key, s)) == original for s in sets):
        raise ValueError("model list or solver settings differ from the original suite")
    if len(subset(sets[0])) != 17 or len(subset(sets[0], 1e-6)) != 12:
        raise ValueError("expected 17 default and 12 strict groups")
    for i, data in enumerate(sets, 1):
        print(f"Run {i}  default median {metric(subset(data)):.4f}x")
    rows = []
    for group in zip(*sets):
        record = group[0].copy()
        for col in record:
            if col.endswith("_us") or "_p9" in col or col.endswith("speedup"):
                record[col] = f"{metric(group, col):.10g}"
            elif not all(x[col] == record[col] for x in group):
                raise ValueError(("nonrepeatable numerical result", col, key(record)))
        check(record)
        record["min_speedup"] = min(float(x["speedup"]) for x in group)
        record["max_speedup"] = max(float(x["speedup"]) for x in group)
        rows.append(record)
    save(root / destination, rows)
    describe(subset(rows), "1e-3")
    describe(subset(rows, 1e-6), "1e-6")
    describe(rows, "All")
    if prefix == "clang":
        compare(root, subset(rows))


if __name__ == "__main__":
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results"
    summarize(directory)
    if all((directory / f"scalar{i}.csv").is_file() for i in (1, 2, 3)):
        print("Scalar check")
        summarize(directory, "scalar", "scalar.csv")
