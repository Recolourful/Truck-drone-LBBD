"""Aggregate instance-level EVPI/VSS bounds and Q2 ranges by problem size."""

import csv
from collections import defaultdict
from statistics import mean

from wind_value import ROOT, instance_catalog, write_table


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    output = ROOT / "results" / "wind_value_k8"
    catalog = instance_catalog()
    scales = {case: paths[0].parents[2].name
              for (case, k), paths in catalog.items() if k == 8}
    values = read_table(output / "evpi_vss.csv")
    q2 = {row["instance"]: float(row["spread_pct"])
          for row in read_table(output / "q2_range.csv")}
    if len(values) != len(scales) or {row["instance"] for row in values} != set(scales) or set(q2) != set(scales):
        raise ValueError("Expected one row per K=8 instance in both inputs")

    groups = defaultdict(list)
    for row in values:
        groups[scales[row["instance"]]].append(row)
    summary = []
    for scale, rows in [("all", values), *sorted(groups.items(), key=lambda item: min(r["instance"] for r in item[1]))]:
        result = dict(scale=scale, instances=len(rows),
                      q2_spread_mean_pct_points=mean(q2[row["instance"]] for row in rows))
        for name, bound_prefix in (("evpi", "evpi"), ("vss", "vss_policy")):
            exact = [float(row[name]) for row in rows if row[name] != ""]
            result[f"{name}_certified"] = len(exact)
            result[f"{name}_mean"] = mean(exact) if len(exact) == len(rows) else None
            result[f"{name}_mean_lower"] = mean(float(row[f"{bound_prefix}_lower"]) for row in rows)
            result[f"{name}_mean_upper"] = mean(float(row[f"{bound_prefix}_upper"]) for row in rows)
        summary.append(result)
    destination = output / "summary_by_scale.csv"
    write_table(destination, summary)
    print(destination)


if __name__ == "__main__":
    main()
