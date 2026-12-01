from pathlib import Path
from translation import run_experiment
from evaluation import evaluate
from model_config import TEMPERATURES

BASE_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":

    input_path = BASE_DIR / "data/processed/devtest_sample.csv"
    output_path = BASE_DIR / "outputs/main_results.csv"

    run_experiment(input_path, output_path, TEMPERATURES)

    results = evaluate(output_path)

    results.to_csv(
        BASE_DIR / "outputs/main_metrics.csv",
        index=False
    )

    print(results.to_string(index=False))