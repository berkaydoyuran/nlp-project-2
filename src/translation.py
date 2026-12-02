import ollama
import csv
import time
from pathlib import Path

from model_config import (
    MODELS,
    SEED,
    TOP_K,
    TOP_P,
    REPEAT_PENALTY
)
def build_prompt(source):
    return (
        "Translate the following English sentence into Turkish. "
        "Preserve its original meaning. "
        "Return only the Turkish translation without any explanation."
        f"\n\n{source}"
    )

def translate(source, model, temperature):
    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": build_prompt(source)
            }
        ],
        options={
            "temperature": temperature,
            "seed": SEED,
            "top_k": TOP_K,
            "top_p": TOP_P,
            "repeat_penalty": REPEAT_PENALTY,
            "num_ctx": 2048,
            "num_predict": 256
        }
    )

    return response.message.content.strip()

def run_experiment(input_path, output_path, temperatures):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(input_path, encoding="utf-8") as file:
        samples = list(csv.DictReader(file))

    with open(output_path, "w",
              encoding="utf-8", newline="") as file:

        writer = csv.writer(file)
        writer.writerow([
            "id", "model", "temperature",
            "source", "reference", "translation",
            "duration"
        ])

        for model in MODELS:
            for temperature in temperatures:
                for index, sample in enumerate(samples, start=1):

                    print(
                        f"{model} | T={temperature} | "
                        f"{index}/{len(samples)}",
                        flush=True
                    )

                    start = time.perf_counter()

                    result = translate(
                        sample["source"], model, temperature
                    )

                    duration = time.perf_counter() - start

                    writer.writerow([
                        sample["id"],
                        model,
                        temperature,
                        sample["source"],
                        sample["reference"],
                        result,
                        round(duration, 2)
                    ])

                    file.flush()