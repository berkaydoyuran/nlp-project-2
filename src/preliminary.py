from pathlib import Path
from translation import run_experiment
from evaluation import evaluate

BASE_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":

    input_path = BASE_DIR / "data/processed/dev_sample.csv"
    output_path = BASE_DIR / "outputs/preliminary_results.csv"

    run_experiment(input_path, output_path, [0.0])

    results = evaluate(output_path)

    results.to_csv(
        BASE_DIR / "outputs/preliminary_metrics.csv",
        index=False
    )

    print(results.to_string(index=False))