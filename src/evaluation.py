from pathlib import Path

import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from nltk.translate.meteor_score import meteor_score
from nltk.tokenize import wordpunct_tokenize


class IdentityStemmer:
    def stem(self, word):
        return word


class NoWordNet:
    def synsets(self, word):
        return []


def evaluate(input_path):
    df = pd.read_csv(input_path, keep_default_na=False)
    results = []

    for (model, temperature), group in df.groupby(
        ["model", "temperature"]
    ):
        hypotheses = group["translation"].tolist()
        references = group["reference"].tolist()

        bleu = BLEU().corpus_score(hypotheses, [references]).score

        chrf = CHRF().corpus_score(hypotheses, [references]).score

        meteor = sum(
            meteor_score(
                [wordpunct_tokenize(ref)],
                wordpunct_tokenize(hyp),
                stemmer=IdentityStemmer(),
                wordnet=NoWordNet()
            )
            for hyp, ref in zip(hypotheses, references)
        ) / len(hypotheses)

        results.append({
            "model": model,
            "temperature": temperature,
            "samples": len(group),
            "BLEU": bleu,
            "METEOR": meteor * 100,
            "chrF": chrf,
            "mean_duration": group["duration"].mean()
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent

    results = evaluate(
        base_dir / "outputs/preliminary_results.csv"
    )

    results.to_csv(
        base_dir / "outputs/preliminary_metrics.csv",
        index=False
    )

    print(results.to_string(index=False))