"""Audit initial fields in WRF/DA output for EAKF and QCF_RHF filters."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

COUPLINGS = {"SC": "oceanAssim1Run1", "WC": "oceanAssim0Run1"}
FILTERS = ("EAKF", "QCF_RHF")
FIELDS_2D = ("T2", "TSK", "PBLH", "OM_ML", "LANDMASK")
# 3-D fields: vertical index 0 = lowest atmosphere level / shallowest ocean level
FIELDS_3D = ("T", "THM", "P", "QVAPOR", "OM_TMP")
FIELDS = FIELDS_2D + FIELDS_3D
STRIDE = 20
VALID_PREFIX = "2018-09-10"
LONG_CSV = "initial_fields_long.csv"
SUMMARY_CSV = "initial_fields_summary.csv"
KEYS = ["filter", "coupling", "member", "cycle", "comparison", "stage", "field"]
METRICS = ["point_count", "mean_diff", "rms_diff", "max_abs_diff", "frac_abs_gt_1e-6"]
GROUP_KEYS = ["filter", "coupling", "cycle", "comparison", "stage", "field"]


def expand_members(values):
    """Expand 'all' to 001..050; otherwise normalize numeric IDs to 3 digits."""
    raw = [str(v) for v in values]
    if any(v.lower() == "all" for v in raw):
        return [f"{i:03d}" for i in range(1, 51)]
    out = [f"{int(v):03d}" if v.isdigit() else v for v in raw]
    return list(dict.fromkeys(out))


def _time0(var):
    row = var[0] if var.ndim >= 2 else var[:]
    if np.ma.isMaskedArray(row):
        row = row.filled(b"" if row.dtype.kind == "S" else "")
    if isinstance(row, (bytes, bytearray)):
        text = bytes(row).decode("ascii", "ignore")
    elif getattr(row, "dtype", None) is not None and row.dtype.kind == "S":
        text = row.tobytes().decode("ascii", "ignore")
    else:
        text = "".join(
            x.decode("ascii", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)
            for x in np.atleast_1d(row)
        )
    return text.strip("\x00 ")


def check_metadata(ds, valid_time):
    """Require Times[0] == valid_time and USE_THETA_M == 0."""
    if "Times" not in ds.variables:
        raise ValueError("missing Times variable")
    found = _time0(ds.variables["Times"])
    if found != valid_time:
        raise ValueError(f"Times mismatch: {found!r} != {valid_time!r}")
    if "USE_THETA_M" in ds.ncattrs():
        value = ds.getncattr("USE_THETA_M")
    elif "USE_THETA_M" in ds.variables:
        value = ds.variables["USE_THETA_M"][...]
    else:
        raise ValueError("missing USE_THETA_M")
    if np.ma.isMaskedArray(value):
        value = value.filled(np.nan)
    arr = np.asarray(value)
    try:
        vals = [
            float(x.decode() if isinstance(x, (bytes, bytearray)) else str(x))
            if arr.dtype.kind in "SUO"
            else float(x)
            for x in arr.reshape(-1)
        ]
    except (TypeError, ValueError):
        vals = []
    if not vals or any(not math.isfinite(v) or v != 0.0 for v in vals):
        raise ValueError(f"USE_THETA_M must be 0, got {value!r}")


def _to_2d_float(data):
    if np.ma.isMaskedArray(data):
        data = np.ma.filled(data.astype(np.float64), np.nan)
    else:
        data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"expected a horizontal 2-D field after selection, got {data.shape}")
    return data


def _read_field(ds, name, lowest=False):
    if name not in ds.variables:
        raise KeyError(f"missing variable {name}")
    var = ds.variables[name]
    dims = tuple(var.dimensions)
    idx = []
    for i, dim in enumerate(dims):
        if dim.lower() == "time":
            idx.append(0)
        elif lowest and i < len(dims) - 2:
            # vertical axis: index 0 = lowest atmosphere level / shallowest ocean level
            idx.append(0)
        else:
            idx.append(slice(None))
    data = var[tuple(idx)] if idx else var[...]
    return _to_2d_float(data)[::STRIDE, ::STRIDE]


def load_stage(path, valid_time):
    """Load and sample all audit fields from one NetCDF file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with nc.Dataset(str(path)) as ds:
        check_metadata(ds, valid_time)
        data = {
            name: _read_field(ds, name, lowest=name in FIELDS_3D)
            for name in FIELDS
        }
    shape = next(iter(data.values())).shape
    if any(v.shape != shape for v in data.values()):
        raise ValueError(f"inconsistent sampled shapes in {path}")
    return data


def sea_of(*stages):
    mask = None
    for stage in stages:
        lm = stage["LANDMASK"]
        current = np.isfinite(lm) & (lm == 0)
        mask = current if mask is None else (mask & current)
    return mask


def summarize_diff(diff):
    diff = np.asarray(diff, dtype=np.float64).ravel()
    n = int(diff.size)
    if n == 0:
        raise ValueError("no valid sampled points in diff")
    total = float(diff.sum())
    sumsq = float(np.dot(diff, diff))
    gt = int(np.count_nonzero(np.abs(diff) > 1e-6))
    return {
        "point_count": n,
        "mean_diff": total / n,
        "rms_diff": math.sqrt(sumsq / n),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "frac_abs_gt_1e-6": gt / n,
    }


def run_audit(root, out, members, cycles):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    long_rows, accum = [], {}

    def add_row(filt, coupling, member, cycle, comparison, stage, field,
                left_field, right_field, diff):
        metrics = summarize_diff(diff)
        long_rows.append({
            "filter": filt, "coupling": coupling, "member": member,
            "cycle": int(cycle), "comparison": comparison, "stage": stage,
            "field": field, "left_field": left_field, "right_field": right_field,
            **metrics,
        })
        gkey = (filt, coupling, int(cycle), comparison, stage, field)
        acc = accum.setdefault(gkey, {
            "point_count": 0, "sum": 0.0, "sumsq": 0.0,
            "max_abs_diff": -math.inf, "gt": 0,
            "left_field": left_field, "right_field": right_field,
        })
        n = metrics["point_count"]
        if n:
            acc["point_count"] += n
            acc["sum"] += metrics["mean_diff"] * n
            acc["sumsq"] += (metrics["rms_diff"] ** 2) * n
            acc["gt"] += int(round(metrics["frac_abs_gt_1e-6"] * n))
            acc["max_abs_diff"] = max(acc["max_abs_diff"], metrics["max_abs_diff"])

    def compare(filt, coupling, member, cycle, comparison, stage, field,
                left_field, right_field, left, right, sea):
        if left.shape != right.shape:
            raise ValueError(f"shape mismatch for {comparison}/{field}: {left.shape} vs {right.shape}")
        ok = sea & np.isfinite(left) & np.isfinite(right)
        if not np.any(ok):
            raise ValueError(
                f"no valid sampled points for {filt}/{coupling}/member {member}/"
                f"cycle {int(cycle):02d}/{comparison}/{stage}/{field}")
        add_row(filt, coupling, member, cycle, comparison, stage, field,
                left_field, right_field, left[ok] - right[ok])

    def add_within(filt, coupling, member, cycle, stage_name, data):
        sea = sea_of(data)
        compare(filt, coupling, member, cycle, "within", stage_name, "T-THM",
                "T", "THM", data["T"], data["THM"], sea)
        compare(filt, coupling, member, cycle, "within", stage_name, "TSK-OM_TMP",
                "TSK", "OM_TMP", data["TSK"], data["OM_TMP"], sea)

    for filt in FILTERS:
        for member in members:
            for h in cycles:
                h = int(h)
                valid_time = f"{VALID_PREFIX}_{h:02d}:00:00"
                f_valid_time = f"{VALID_PREFIX}_{h:02d}:30:00"
                tag = f"10_{h:02d}_00"
                loaded = {}
                for coupling, experiment in COUPLINGS.items():
                    base = root / experiment / filt
                    wrfout_dir = base / "wrfout" / tag / member
                    a_path = base / "analysis" / tag / f"analysis_d02.mem{member}"
                    z_path = wrfout_dir / f"wrfout_d02_{valid_time}"
                    # F: +0.5 h wrfout sharing the Z tag directory, valid_time ending :30:00
                    f_path = wrfout_dir / f"wrfout_d02_{f_valid_time}"
                    A = load_stage(a_path, valid_time)
                    Z = load_stage(z_path, valid_time)
                    F = load_stage(f_path, f_valid_time)
                    B = None
                    if h > 0:
                        b_tag = f"10_{h - 3:02d}_00"
                        B = load_stage(
                            base / "wrfout" / b_tag / member /
                            f"wrfout_d02_{valid_time}", valid_time)
                    loaded[coupling] = {"A": A, "Z": Z, "F": F, "B": B}

                    for field in FIELDS:
                        if B is not None:
                            compare(filt, coupling, member, h, "A-B", "A-B",
                                    field, field, field, A[field], B[field], sea_of(A, B))
                        compare(filt, coupling, member, h, "Z-A", "Z-A",
                                field, field, field, Z[field], A[field], sea_of(Z, A))
                    add_within(filt, coupling, member, h, "A", A)
                    add_within(filt, coupling, member, h, "Z", Z)
                    add_within(filt, coupling, member, h, "F", F)
                    if B is not None:
                        add_within(filt, coupling, member, h, "B", B)

                for stage in ("A", "Z", "F"):
                    sc, wc = loaded["SC"][stage], loaded["WC"][stage]
                    sea = sea_of(sc, wc)
                    for field in FIELDS:
                        compare(filt, "SC-WC", member, h, "SC-WC", stage,
                                field, field, field, sc[field], wc[field], sea)

    if not long_rows:
        raise ValueError("no valid sampled points in audit")
    long_cols = KEYS + ["left_field", "right_field"] + METRICS
    pd.DataFrame(long_rows, columns=long_cols).to_csv(out / LONG_CSV, index=False)

    summary_rows = []
    for gkey, acc in accum.items():
        row = dict(zip(GROUP_KEYS, gkey))
        row["left_field"] = acc["left_field"]
        row["right_field"] = acc["right_field"]
        n = acc["point_count"]
        row["point_count"] = n
        if n:
            row["mean_diff"] = acc["sum"] / n
            row["rms_diff"] = math.sqrt(acc["sumsq"] / n)
            row["max_abs_diff"] = acc["max_abs_diff"]
            row["frac_abs_gt_1e-6"] = acc["gt"] / n
        else:
            row.update({"mean_diff": np.nan, "rms_diff": np.nan,
                        "max_abs_diff": np.nan, "frac_abs_gt_1e-6": np.nan})
        summary_rows.append(row)
    summary_cols = GROUP_KEYS + ["left_field", "right_field"] + METRICS
    pd.DataFrame(summary_rows, columns=summary_cols).to_csv(out / SUMMARY_CSV, index=False)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="root containing oceanAssim*Run1 folders")
    parser.add_argument("--out", required=True, type=Path, help="output directory for CSV files")
    parser.add_argument("--members", nargs="+", default=["001", "025", "050"],
                        help="member IDs (3 digits) or 'all' for 001..050")
    parser.add_argument("--cycles", nargs="+", type=int, default=[0, 3, 6],
                        help="cycle hours, e.g. 0 3 6")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_audit(args.root, args.out, expand_members(args.members), args.cycles)


if __name__ == "__main__":
    main()
