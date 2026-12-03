"""Optional diagnostic experiments; edit the settings below before running."""

import time
from datetime import datetime
from pathlib import Path

import httpx
import ollama
import pandas as pd

from evaluation import evaluate
from model_config import SEED, TOP_K, TOP_P
from translation import build_prompt

BASE_DIR = Path(__file__).resolve().parent.parent

# Diagnostic settings (independent of the main experiment).
MODEL = "phi4-mini:3.8b"
DATASET = "dev_sample.csv"
SENTENCE_IDS = None  # None: all samples; otherwise use a list of dataset IDs.
TEMPERATURE = 0.0
CONFIGURATIONS = [
    ("B", 256, 1.0),
    ("C", -1, 1.1),
    ("D", 256, 1.1),
]
# Each tuple contains: configuration, num_predict, repeat_penalty.
# Add ("A", -1, 1.0) to rerun the original baseline.

client = ollama.Client(timeout=60.0)


def diagnostic_translate(source, num_predict, repeat_penalty):
    response = client.chat(
        model=MODEL,
        messages=[{"role": "user", "content": build_prompt(source)}],
        options={
            "temperature": TEMPERATURE,
            "seed": SEED,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "repeat_penalty": repeat_penalty,
            "num_ctx": 2048,
            "num_predict": num_predict,
        },
    )
    return response.message.content.strip(), response.done_reason


def run_diagnostics():
    samples = pd.read_csv(BASE_DIR / "data/processed" / DATASET,
                          keep_default_na=False)

    if SENTENCE_IDS is not None:
        missing = set(SENTENCE_IDS) - set(samples["id"])
        if missing:
            raise ValueError(f"Unknown sentence IDs: {missing}")
        samples = samples[samples["id"].isin(SENTENCE_IDS)]

    if samples.empty:
        raise ValueError("No diagnostic samples selected.")

    # Keep each diagnostic run separate from previous experiments.
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = BASE_DIR / "outputs/diagnostics" / run_id
    output_dir.mkdir(parents=True)
    summary = []

    for config, num_predict, repeat_penalty in CONFIGURATIONS:
        rows = []

        for index, (_, sample) in enumerate(samples.iterrows(), start=1):
            print(f"Config {config} | {index}/{len(samples)}", flush=True)
            start = time.perf_counter()
            error = ""

            try:
                result, done_reason = diagnostic_translate(
                    sample["source"], num_predict, repeat_penalty
                )
                if not result:
                    error = "Empty response"
            except (ollama.ResponseError, httpx.RequestError,
                    ConnectionError) as exc:
                result = ""
                done_reason = "error"
                error = str(exc)

            rows.append({
                "id": sample["id"],
                "model": MODEL,
                "temperature": TEMPERATURE,
                "source": sample["source"],
                "reference": sample["reference"],
                "translation": result,
                "duration": round(time.perf_counter() - start, 2),
                "configuration": config,
                "num_predict": num_predict,
                "repeat_penalty": repeat_penalty,
                "done_reason": done_reason,
                "error": error,
            })

        df = pd.DataFrame(rows)
        output_path = output_dir / f"diagnostic_{config}.csv"
        df.to_csv(output_path, index=False)

        # Failed responses remain empty hypotheses in the evaluation.
        metrics = evaluate(output_path)
        metrics["configuration"] = config
        metrics["num_predict"] = num_predict
        metrics["repeat_penalty"] = repeat_penalty
        metrics["failed"] = df["translation"].eq("").sum()
        metrics["length_stops"] = df["done_reason"].eq("length").sum()
        summary.append(metrics)

    results = pd.concat(summary, ignore_index=True)
    results.to_csv(output_dir / "diagnostic_metrics.csv", index=False)
    print(results.to_string(index=False))
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    run_diagnostics()