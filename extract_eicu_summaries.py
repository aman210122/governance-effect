"""
extract_eicu_summaries.py

Constructs discharge-summary-style documents from the eICU Collaborative Research Database
(eICU CRD v2.0). Used to produce the 200 structured patient summaries from 208 US hospitals
for the cross-institution replication analysis in Section 3.1 of the manuscript.

Background:
    Unlike MIMIC-IV, eICU CRD does not contain native clinician-authored discharge summary
    documents. Following manuscript Methods Section 2.3, we construct comparable summaries
    by concatenating real demographics, past medical history, active diagnoses, medications,
    treatments, free-text clinical note fragments, and discharge disposition from the
    eICU CRD tables for each ICU stay. The resulting documents contain entirely real
    patient data, formatted in a structure comparable to MIMIC-IV discharge summaries
    (mean 1,426 characters vs 1,413 characters MIMIC-IV).

Usage:
    python extract_eicu_summaries.py --eicu-path /path/to/eicu_crd_v2.0 --n-summaries 200

Output:
    eicu_summaries_200/note_00.txt through note_199.txt
    eicu_summaries_200/manifest.csv (stay IDs and source hospitals)

Requires:
    PhysioNet credentialed access to eICU CRD v2.0:
    https://physionet.org/content/eicu-crd/2.0/
"""

import argparse
import csv
import os
from pathlib import Path
import pandas as pd


def construct_summary(patient_row, diagnosis_rows, medication_rows, treatment_rows,
                      pmh_rows, note_rows, discharge_disposition):
    """
    Concatenate real eICU fields into a discharge-summary-style document.

    Field order matches manuscript Methods Section 2.3:
    demographics, past medical history, active diagnoses, medications, treatments,
    free-text clinical note fragments, discharge disposition.
    """
    parts = []
    parts.append(f"PATIENT DEMOGRAPHICS\nAge: {patient_row.get('age', 'NA')}\n"
                 f"Gender: {patient_row.get('gender', 'NA')}\n"
                 f"Ethnicity: {patient_row.get('ethnicity', 'NA')}\n"
                 f"Admission Source: {patient_row.get('unitAdmitSource', 'NA')}")

    if pmh_rows is not None and len(pmh_rows) > 0:
        pmh = "; ".join(str(r) for r in pmh_rows if pd.notna(r))
        parts.append(f"PAST MEDICAL HISTORY\n{pmh}")

    if diagnosis_rows is not None and len(diagnosis_rows) > 0:
        diags = "\n".join(f"- {d}" for d in diagnosis_rows if pd.notna(d))
        parts.append(f"ACTIVE DIAGNOSES\n{diags}")

    if medication_rows is not None and len(medication_rows) > 0:
        meds = "\n".join(f"- {m}" for m in medication_rows if pd.notna(m))
        parts.append(f"MEDICATIONS\n{meds}")

    if treatment_rows is not None and len(treatment_rows) > 0:
        treats = "\n".join(f"- {t}" for t in treatment_rows if pd.notna(t))
        parts.append(f"TREATMENTS\n{treats}")

    if note_rows is not None and len(note_rows) > 0:
        notes = "\n".join(str(n) for n in note_rows[:5] if pd.notna(n))
        parts.append(f"CLINICAL NOTES\n{notes}")

    if discharge_disposition:
        parts.append(f"DISCHARGE DISPOSITION\n{discharge_disposition}")

    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Construct eICU summary documents.")
    parser.add_argument("--eicu-path", required=True, help="Path to eICU CRD v2.0 directory")
    parser.add_argument("--n-summaries", type=int, default=200, help="Number of summaries to construct")
    parser.add_argument("--output-dir", default="eicu_summaries_200", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stay selection")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    eicu = Path(args.eicu_path)

    patient_df = pd.read_csv(eicu / "patient.csv.gz", compression="gzip")
    diagnosis_df = pd.read_csv(eicu / "diagnosis.csv.gz", compression="gzip")
    medication_df = pd.read_csv(eicu / "medication.csv.gz", compression="gzip")
    treatment_df = pd.read_csv(eicu / "treatment.csv.gz", compression="gzip")
    pmh_df = pd.read_csv(eicu / "pastHistory.csv.gz", compression="gzip")
    note_df = pd.read_csv(eicu / "note.csv.gz", compression="gzip")

    sampled = patient_df.sample(n=args.n_summaries, random_state=args.seed).reset_index(drop=True)

    manifest_rows = []
    for i, row in sampled.iterrows():
        stay_id = row["patientunitstayid"]
        hospital_id = row.get("hospitalid", "NA")

        diags = diagnosis_df[diagnosis_df["patientunitstayid"] == stay_id]["diagnosisstring"].tolist()
        meds = medication_df[medication_df["patientunitstayid"] == stay_id]["drugname"].tolist()
        treats = treatment_df[treatment_df["patientunitstayid"] == stay_id]["treatmentstring"].tolist()
        pmh = pmh_df[pmh_df["patientunitstayid"] == stay_id]["pasthistoryvalue"].tolist()
        notes = note_df[note_df["patientunitstayid"] == stay_id]["notetext"].tolist()
        disposition = row.get("unitDischargeStatus", "NA")

        summary = construct_summary(row, diags, meds, treats, pmh, notes, disposition)

        out_path = Path(args.output_dir) / f"note_{i:02d}.txt"
        out_path.write_text(summary)

        manifest_rows.append({"index": i, "stay_id": stay_id, "hospital_id": hospital_id,
                              "n_chars": len(summary)})

    with open(Path(args.output_dir) / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "stay_id", "hospital_id", "n_chars"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    mean_chars = sum(r["n_chars"] for r in manifest_rows) / len(manifest_rows)
    print(f"Wrote {len(manifest_rows)} summaries to {args.output_dir}/ (mean length {mean_chars:.0f} chars)")


if __name__ == "__main__":
    main()
