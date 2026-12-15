#!/usr/bin/env python3
from pathlib import Path
import argparse
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent

AGENT = ROOT / "agents" / "avera_agent.py"
REPORT_GENERATOR = ROOT / "report_generator.py"
FEATURES = ROOT / "feasibility_v3_features.csv"
RESULTS = ROOT / "feasibility_v3_results.csv"
GROUND_TRUTH = ROOT / "feasibility_v3_ground_truth.csv"
REPORTS = ROOT / "reports"


def require(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path.name}")


def case_exists(evidence_id: str) -> bool:
    df = pd.read_csv(RESULTS, usecols=["evidence_id"])
    return evidence_id in set(df["evidence_id"].astype(str))


def run_command(args):
    print("\n" + "=" * 72)
    print("RUNNING:", " ".join(str(x) for x in args))
    print("=" * 72 + "\n")
    result = subprocess.run(args, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def show_evaluation(evidence_id: str):
    if not GROUND_TRUTH.exists():
        print("\nGround-truth file not found, so evaluation was skipped.")
        return

    truth = pd.read_csv(GROUND_TRUTH)
    row = truth[truth["evidence_id"].astype(str) == evidence_id]

    print("\n" + "=" * 72)
    print("RESEARCH EVALUATION — REVEALED ONLY AFTER FORENSIC OUTPUT")
    print("=" * 72)

    if row.empty:
        print("No ground-truth row found for this case.")
        return

    r = row.iloc[0]
    print(f"Evidence ID:      {evidence_id}")
    print(f"Actual tampered:  {r.get('actual_tampered')}")
    print(f"Tamper type:      {r.get('tamper_type')}")
    print(f"Labelled rows:    {r.get('labelled_rows')}")
    print("\nThis ground truth was not supplied to the LLM or PDF generator.")


def main():
    parser = argparse.ArgumentParser(
        description="Run the AVERA agent and generate the examiner PDF in one command."
    )
    parser.add_argument(
        "--case",
        required=True,
        help="Evidence ID, e.g. subtle_rep03_case0004",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="After the forensic PDF is finished, reveal the hidden research ground truth.",
    )
    args = parser.parse_args()

    require(AGENT, "agent script")
    require(REPORT_GENERATOR, "report generator")
    require(FEATURES, "v3 feature file")
    require(RESULTS, "v3 result file")

    if not case_exists(args.case):
        raise SystemExit(
            f"Case '{args.case}' was not found in feasibility_v3_results.csv."
        )

    print("\nAVERA case pipeline")
    print(f"Case: {args.case}")
    print("Ground truth remains hidden during forensic analysis.")

    # 1) LLM forensic investigation + citation verification.
    run_command([
        sys.executable,
        str(AGENT),
        "--case",
        args.case,
    ])

    # 2) Examiner-ready PDF + deterministic figures.
    run_command([
        sys.executable,
        str(REPORT_GENERATOR),
        "--case",
        args.case,
    ])

    pdf_path = REPORTS / args.case / "AVERA_Report.pdf"

    print("\n" + "=" * 72)
    print("AVERA CASE COMPLETE")
    print("=" * 72)
    print(f"Case: {args.case}")
    print(f"PDF:  {pdf_path}")
    print("Forensic analysis finished before any ground truth was revealed.")

    if args.evaluate:
        show_evaluation(args.case)


if __name__ == "__main__":
    main()
