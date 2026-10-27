"""Descriptive cohort table and participant flow, without model changes."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from bmd_regression.evaluation.reporting import save_figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_directory
    config = yaml.safe_load((run / "config.resolved.yaml").read_text(encoding="utf-8"))
    manifest = pd.read_csv(run / "manifest.csv", dtype={"patient_id": str}, keep_default_na=False)
    splits = pd.read_csv(run / "splits.csv", dtype={"patient_id": str})
    tables = {s["name"]: pd.read_excel(s["file"], sheet_name=config["data"]["sheet_name"], dtype=object)
              for s in config["data"]["label_sources"]}
    rows = []
    for _, row in manifest.iterrows():
        references = json.loads(row.label_sources)
        ages, sexes = set(), set()
        for ref in references:
            label = tables[ref["name"]].iloc[ref["excel_row"] - 2]
            age = pd.to_numeric(label["年龄（岁）"], errors="coerce")
            if pd.notna(age):
                ages.add(float(age))
            if label["性别"] in {"男", "女"}:
                sexes.add({"男": "Male", "女": "Female"}[label["性别"]])
        rows.append({"patient_id": row.patient_id,
                     "age_years": next(iter(ages)) if len(ages) == 1 else np.nan,
                     "sex": next(iter(sexes)) if len(sexes) == 1 else "Unknown",
                     "demographic_conflict": len(ages) > 1 or len(sexes) > 1,
                     "available_vertebrae": sum(bool(row[f"path_{v}"]) for v in config["data"]["vertebrae"])})
    patients = manifest.merge(pd.DataFrame(rows), on="patient_id", validate="one_to_one").merge(splits, on="patient_id", validate="one_to_one")
    patients[["patient_id", "split", "age_years", "sex", "available_vertebrae", "demographic_conflict"]].to_csv(run / "cohort_demographics.csv", index=False)
    stats = []
    for name, group in [("All eligible", patients), *[(s, patients[patients.split == s]) for s in ["train", "val", "test"]]]:
        age = group.age_years.dropna()
        stats.append({"cohort": name, "n": len(group), "age_mean": age.mean(), "age_sd": age.std(ddof=1),
                      "age_min": age.min(), "age_max": age.max(), "age_missing": group.age_years.isna().sum(),
                      "female_n": group.sex.eq("Female").sum(), "male_n": group.sex.eq("Male").sum(),
                      "sex_unknown": group.sex.eq("Unknown").sum(), "bmd_mean": group.target.mean(),
                      "bmd_sd": group.target.std(ddof=1), "bmd_min": group.target.min(), "bmd_max": group.target.max(),
                      "batch_2025_n": group.image_source.eq("batch_2025").sum(),
                      "batch_2026_n": group.image_source.eq("batch_2026").sum(),
                      "vertebrae_median": group.available_vertebrae.median(),
                      "vertebrae_min": group.available_vertebrae.min(), "vertebrae_max": group.available_vertebrae.max()})
    table = pd.DataFrame(stats)
    table.to_csv(run / "table1_cohort_characteristics.csv", index=False)
    lines = ["# Cohort characteristics", "", "Ages and sex are reported from source spreadsheets, without inference. Inconsistent duplicate demographic values are recorded as missing/unknown, not resolved automatically.", "", "| Cohort | n | Age, mean ± SD (years) | Female / Male | BMD, mean ± SD (g/cm²) | Available vertebrae, median (range) |", "|---|---:|---:|---:|---:|---:|"]
    for _, r in table.iterrows():
        lines.append(f"| {r.cohort} | {int(r.n)} | {r.age_mean:.1f} ± {r.age_sd:.1f} | {int(r.female_n)} / {int(r.male_n)} | {r.bmd_mean:.3f} ± {r.bmd_sd:.3f} | {r.vertebrae_median:.0f} ({r.vertebrae_min:.0f}–{r.vertebrae_max:.0f}) |")
    (run / "table1_cohort_characteristics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    audit = json.loads((Path(config["output"]["root"]) / "prepared" / run.name / "audit.json").read_text())
    summary = audit["summary"]
    matched = summary["image_patient_count"] + summary["label_patient_count"] - summary["candidate_patient_count"]
    eligible = set(manifest.patient_id)
    matched_excluded = [x for x in audit["excluded_patients"] if x["label_sources"] and "no_images" not in x["reasons"]]
    priority = [({"multiple_image_sources", "duplicate_vertebra_files", "conflicting_labels"}, "Duplicate/disputed IDs"),
                ({"missing_or_invalid_target"}, "Missing report-level BMD"), ({"insufficient_vertebrae"}, "Fewer than three vertebrae")]
    groups = []
    remaining = matched_excluded.copy()
    for reasons, label in priority:
        found = [x for x in remaining if set(x["reasons"]) & reasons]
        groups.append(f"{label}: {len(found)}")
        remaining = [x for x in remaining if x not in found]
    assert not remaining and matched - len(matched_excluded) == len(eligible)
    fig, ax = plt.subplots(figsize=(9, 8))
    (run / "figures").mkdir(exist_ok=True)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis("off")
    def box(x, y, text, color="#e9f0f7", fontsize=10):
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
                bbox={"boxstyle": "round,pad=0.55", "facecolor": color, "edgecolor": "#4b6278"})
    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#4b6278", "linewidth": 1.2})
    box(.24, .91, f"Uploaded imaging\n{summary['image_patient_count']} unique IDs")
    box(.76, .91, f"BMD spreadsheets\n{sum(len(t) for t in tables.values())} records → {summary['label_patient_count']} unique valid IDs")
    arrow((.24, .86), (.43, .75)); arrow((.76, .86), (.57, .75))
    box(.50, .71, f"Matched imaging and labels\nn = {matched}")
    box(.20, .55, f"Unmatched imaging IDs: {summary['exclusion_reason_counts']['no_label']}\nUnmatched label IDs: {summary['exclusion_reason_counts']['no_images']}", color="#f6f1eb", fontsize=9)
    box(.76, .50, "Excluded matched IDs\n" + "\n".join(groups), color="#f6f1eb", fontsize=9)
    arrow((.56, .66), (.72, .57)); arrow((.50, .66), (.50, .38))
    box(.50, .33, f"Eligible unique patients\nn = {len(manifest)}")
    counts = splits.split.value_counts()
    for x, split, label in [(.19, "train", "Training"), (.50, "val", "Validation"), (.81, "test", "Held-out internal test")]:
        arrow((.50, .28), (x, .17)); box(x, .12, f"{label}\nn = {counts[split]}")
    save_figure(fig, run / "figures/participant_flow")
    print(json.dumps({"n": len(manifest), "demographic_conflicts": int(patients.demographic_conflict.sum()),
                      "age_missing": int(patients.age_years.isna().sum()), "sex_unknown": int(patients.sex.eq('Unknown').sum())}))


if __name__ == "__main__":
    main()
