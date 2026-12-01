import ollama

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
            "num_predict": -1
        }
    )

    return response.message.content.strip()

if __name__ == "__main__":
    import csv

    with open("data/processed/dev_sample.csv", encoding="utf-8") as file:
        sample = next(csv.DictReader(file))

    print("Source:", sample["source"])
    print("Reference:", sample["reference"])

    for model in MODELS:
        print(model, ":", translate(sample["source"], model, 0.0))