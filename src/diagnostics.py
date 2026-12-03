import time
import ollama
import httpx
import pandas as pd
from pathlib import Path

from translation import build_prompt
from evaluation import evaluate
from model_config import SEED, TOP_K, TOP_P

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL = "phi4-mini:3.8b"

CONFIGURATIONS = [
    ("B", 256, 1.0),
    ("C", -1, 1.1),
    ("D", 256, 1.1)
]

client = ollama.Client(timeout=60.0)

def diagnostic_translate(source, num_predict, repeat_penalty):
    response = client.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": build_prompt(source)
            }
        ],
        options={
            "temperature": 0.0,
            "seed": SEED,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "repeat_penalty": repeat_penalty,
            "num_ctx": 2048,
            "num_predict": num_predict
        }
    )

    return response.message.content.strip(), response.done_reason

def run_diagnostics():
    samples = pd.read_csv(
        BASE_DIR / "data/processed/dev_sample.csv"
    )

    summary = []

    for config, num_predict, repeat_penalty in CONFIGURATIONS:
        rows = []

        for index, sample in samples.iterrows():

            print(f"Config {config} | {index + 1}/10", flush=True)

            start = time.perf_counter()
            error = ""

            try:
                result, done_reason = diagnostic_translate(
                    sample["source"],
                    num_predict,
                    repeat_penalty
                )

            except (ollama.ResponseError, httpx.RequestError,
                    ConnectionError) as exc:
                result = ""
                done_reason = "error"
                error = str(exc)

            duration = time.perf_counter() - start

            rows.append({
                "id": sample["id"],
                "model": MODEL,
                "temperature": 0.0,
                "source": sample["source"],
                "reference": sample["reference"],
                "translation": result,
                "duration": round(duration, 2),
                "done_reason": done_reason,
                "error": error
            })

        df = pd.DataFrame(rows)

        output_path = (
            BASE_DIR / f"outputs/diagnostic_{config}.csv"
        )

        df.to_csv(output_path, index=False)

        metrics = evaluate(output_path)

        metrics["configuration"] = config
        metrics["num_predict"] = num_predict
        metrics["repeat_penalty"] = repeat_penalty
        metrics["failed"] = (df["done_reason"] == "error").sum()
        metrics["length_stops"] = (df["done_reason"] == "length").sum()

        summary.append(metrics)

    results = pd.concat(summary, ignore_index=True)

    results.to_csv(
        BASE_DIR / "outputs/diagnostic_metrics.csv",
        index=False
    )

    print(results.to_string(index=False))


if __name__ == "__main__":
    run_diagnostics()