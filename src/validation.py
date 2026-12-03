"""Check main experiment integrity and flag suspicious outputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from model_config import MODELS, TEMPERATURES

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
DATASET_PATH = BASE_DIR / "data/processed/devtest_sample.csv"
RESULTS_PATH = OUTPUT_DIR / "main_results.csv"
METRICS_PATH = OUTPUT_DIR / "main_metrics.csv"
KEYS = ["id", "model", "temperature"]
METRIC_KEYS = ["model", "temperature"]
METRIC_COLUMNS = ["samples", "BLEU", "METEOR", "chrF", "mean_duration"]


def check_dataset(dataset):
    """Verify sampled IDs and text against the local raw FLORES files."""
    raw_dir = BASE_DIR / "data/raw/devtest"
    source = (raw_dir / "eng_Latn.devtest").read_text(
        encoding="utf-8"
    ).splitlines()
    reference = (raw_dir / "tur_Latn.devtest").read_text(
        encoding="utf-8"
    ).splitlines()

    return (
        len(source) == len(reference)
        and len(dataset) == 100
        and dataset["id"].is_unique
        and all(
            1 <= row.id <= len(source)
            and source[row.id - 1] == row.source
            and reference[row.id - 1] == row.reference
            for row in dataset.itertuples(index=False)
        )
    )


def check_records(dataset, results):
    """Check the full expected set of sentence/model/temperature keys."""
    expected = {
        (sentence_id, model, temperature)
        for sentence_id in dataset["id"]
        for model in MODELS
        for temperature in TEMPERATURES
    }
    observed = set(results[KEYS].itertuples(index=False, name=None))

    merged = results.merge(dataset, on="id", how="left",
                           suffixes=("", "_expected"))

    return {
        "expected_records": len(expected),
        "actual_records": len(results),
        "missing_keys": len(expected - observed),
        "unexpected_keys": len(observed - expected),
        "duplicate_records": int(results.duplicated(KEYS).sum()),
        "source_mismatches": int((merged["source"] !=
                                  merged["source_expected"]).sum()),
        "reference_mismatches": int((merged["reference"] !=
                                     merged["reference_expected"]).sum()),
        "invalid_durations": int((~np.isfinite(results["duration"]) |
                                  (results["duration"] < 0)).sum()),
    }


def repetition_ratio(text):
    """Fraction of repeated word trigrams; a heuristic, not a quality score."""
    words = text.lower().split()
    if len(words) < 10:
        return 0.0
    trigrams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(trigrams)) / len(trigrams)


def analyze_outputs(results):
    df = results.copy()
    df["word_count"] = df["translation"].str.split().str.len()
    df["empty_output"] = df["translation"].str.strip().eq("")
    df["length_ratio"] = (df["translation"].str.len() /
                          df["reference"].str.len().replace(0, np.nan))
    df["long_output"] = df["length_ratio"] > 3
    df["repetition_ratio"] = df["translation"].map(repetition_ratio)
    df["repetitive_output"] = df["repetition_ratio"] >= 0.5
    df["flagged"] = (df["empty_output"] | df["long_output"] |
                     df["repetitive_output"])

    summary = df.groupby(METRIC_KEYS, as_index=False).agg(
        samples=("id", "size"),
        mean_word_count=("word_count", "mean"),
        empty_outputs=("empty_output", "sum"),
        long_outputs=("long_output", "sum"),
        repetitive_outputs=("repetitive_output", "sum"),
        flagged_outputs=("flagged", "sum"),
    )

    return summary, df[df["flagged"]].copy()


def verify_metrics():
    """Recalculate using the existing evaluation module."""
    from evaluation import evaluate

    saved = pd.read_csv(METRICS_PATH).sort_values(METRIC_KEYS)
    recalculated = evaluate(RESULTS_PATH).sort_values(METRIC_KEYS)
    saved = saved.reset_index(drop=True)
    recalculated = recalculated.reset_index(drop=True)

    if not saved[METRIC_KEYS].equals(recalculated[METRIC_KEYS]):
        return False

    return bool(np.allclose(saved[METRIC_COLUMNS],
                            recalculated[METRIC_COLUMNS],
                            atol=1e-6, rtol=0))


def main():
    dataset = pd.read_csv(DATASET_PATH, keep_default_na=False)
    results = pd.read_csv(RESULTS_PATH, keep_default_na=False)

    dataset_ok = check_dataset(dataset)
    checks = check_records(dataset, results)
    records_ok = (
        checks["expected_records"] == checks["actual_records"]
        and all(value == 0 for key, value in checks.items()
                if key not in ["expected_records", "actual_records"])
    )

    summary, anomalies = analyze_outputs(results)
    summary.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
    anomalies.to_csv(OUTPUT_DIR / "validation_anomalies.csv", index=False)

    print("\nDATA INTEGRITY")
    print(f"Raw dataset match: {dataset_ok}")
    for key, value in checks.items():
        print(f"{key}: {value}")
    print(f"Record integrity: {records_ok}")

    print("\nOUTPUT ANOMALIES")
    print(summary.to_string(index=False))

    metrics_ok = verify_metrics() if dataset_ok and records_ok else None
    print(f"\nSaved metrics match recalculated metrics: {metrics_ok}")
    print("Anomaly flags require manual inspection; no outputs were removed.")

    if not (dataset_ok and records_ok and metrics_ok):
        raise SystemExit("Validation failed or metric verification was skipped.")


if __name__ == "__main__":
    main()