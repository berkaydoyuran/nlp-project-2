from pathlib import Path
import random
import csv

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SEED = 42


def load_data(split):
    source = (RAW_DIR / split / f"eng_Latn.{split}").read_text(
        encoding="utf-8"
    ).splitlines()

    reference = (RAW_DIR / split / f"tur_Latn.{split}").read_text(
        encoding="utf-8"
    ).splitlines()

    if len(source) != len(reference):
        raise ValueError("Sentence counts do not match.")

    if any(not line.strip() for line in source + reference):
        raise ValueError("Empty sentences detected.")

    return list(zip(source, reference))


def sample_data(data, sample_size):
    indices = random.Random(SEED).sample(range(len(data)), sample_size)

    return [(i + 1, *data[i]) for i in indices]


def save_data(data, filename):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with open(PROCESSED_DIR / filename, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "source", "reference"])
        writer.writerows(data)


def main():
    dev = load_data("dev")
    devtest = load_data("devtest")

    dev_sample = sample_data(dev, 10)
    devtest_sample = sample_data(devtest, 100)

    save_data(dev_sample, "dev_sample.csv")
    save_data(devtest_sample, "devtest_sample.csv")

    print("Data preparation completed.")


if __name__ == "__main__":
    main()