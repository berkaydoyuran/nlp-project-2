# NLP Project II — English-to-Turkish Machine Translation

A local LLM experiment comparing English-to-Turkish translation quality and end-to-end request latency across two models and three temperature settings. All translation inference runs locally through Ollama; no cloud LLM API is used.

## Research design

- **Dataset:** FLORES-200, English (`eng_Latn`) and Turkish (`tur_Latn`). The original `dev` and `devtest` splits contain 997 and 1,012 aligned pairs. Random sampling without replacement selects 10 development and 100 development-test pairs, respectively. Original sentence IDs and reference text are preserved.
- **Models:** `phi4-mini:3.8b` and `qwen3:4b-instruct`. Both locally installed model tags were verified as **Q4_K_M** using `ollama show`.
- **Independent variables:** model and temperature (0.0, 0.5, 1.0).
- **Controlled settings (completed main run):** dataset seed 42, generation seed 42, top_k 20, top_p 0.95, repeat_penalty 1.1, num_ctx 2048, num_predict 256, shared zero-shot prompt and shared test sample.
- **Dependent variables:** BLEU, METEOR, chrF and mean end-to-end request latency.
- **Main experiment:** 2 models × 3 temperatures × 100 sentence pairs = 600 outputs.

Initial experiments with Llama 3.2 and thinking-enabled Qwen3 revealed incomplete translations and unwanted reasoning. These were replaced by Phi-4 Mini and Qwen3 Instruct. The original preliminary experiment used repeat_penalty 1.0 and num_predict -1; the main settings were revised after runtime errors. The diagnostic study investigates these changes separately.

## Verified local environment

| Component | Verified value |
|---|---|
| Ollama | `0.40.19` |
| Phi-4 Mini | `phi4-mini:3.8b` — 3.8B, `phi3`, Q4_K_M |
| Qwen3 Instruct | `qwen3:4b-instruct` — 4.0B, `qwen3`, Q4_K_M |
| SacreBLEU | `2.6.0` |

These values were checked after the main experiment. Historical model digests and the runtime version at the time of the original run were not independently logged. The installed Qwen3 Instruct tag reports a `thinking` capability; the pipeline does not explicitly set a thinking flag. The model defaults shown by `ollama show` are distinct from the explicit main-run generation settings above.

## Repository structure

```text
nlp-project-2/
├── data/
│   ├── raw/
│   │   ├── dev/                 # eng_Latn.dev, tur_Latn.dev
│   │   └── devtest/             # eng_Latn.devtest, tur_Latn.devtest
│   └── processed/              # dev_sample.csv, devtest_sample.csv
├── src/
│   ├── data_preparation.py     # Load, pair, sample and export data
│   ├── model_config.py         # Models and generation settings
│   ├── translation.py          # Prompt, local inference, experiment runner
│   ├── evaluation.py           # Compute quality metrics and latency
│   ├── preliminary.py          # Small-scale translation + evaluation
│   ├── main.py                 # Main translation + evaluation
│   ├── validation.py           # Integrity, anomalies, metric verification
│   ├── diagnostics.py          # Optional configurable diagnostic utility
│   └── visualization.py        # Generate plots from existing results
├── outputs/                    # Experimental CSVs and figures
├── requirements.txt
├── report.txt                  # Development notes
└── README.md
```

## Installation (Windows PowerShell)

Install Python 3 and [Ollama](https://ollama.com/). Run these commands from the repository root. Ensure the Ollama service is running (start `ollama serve` only if it is not already running).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull phi4-mini:3.8b
ollama pull qwen3:4b-instruct
ollama --version
ollama show phi4-mini:3.8b
ollama show qwen3:4b-instruct
```

Dependencies: `ollama`, `pandas`, `sacrebleu`, `nltk`, `matplotlib`, `numpy`, and `httpx`. The last two are imported by validation/diagnostics and should be explicitly listed in `requirements.txt` (even if installed transitively). No WordNet download is required for the configured METEOR implementation. If the raw files are missing, obtain FLORES-200 from the [official repository](https://github.com/facebookresearch/flores) and place the four English/Turkish files in the paths above.

## Running the experiment

```powershell
.\.venv\Scripts\python.exe src/data_preparation.py
.\.venv\Scripts\python.exe src/preliminary.py
.\.venv\Scripts\python.exe src/main.py
.\.venv\Scripts\python.exe src/validation.py
.\.venv\Scripts\python.exe src/visualization.py
```

The preliminary run generates 20 translations at temperature 0.0; the main run generates 600. Each entry point calls the shared translation and evaluation modules sequentially. The current preliminary script uses the current generation configuration, not necessarily the original historical preliminary settings. Validation recalculates metrics and checks the expected experiment keys, dataset alignment, output anomalies and durations. Visualization reads saved CSVs without calling Ollama.

**Optional diagnostics:** Edit `MODEL`, `DATASET`, `SENTENCE_IDS`, `TEMPERATURE` and `CONFIGURATIONS` at the top of `src/diagnostics.py`, then run:

```powershell
.\.venv\Scripts\python.exe src/diagnostics.py
```

This utility records failed requests and termination reasons, evaluates selected configurations and saves each run separately under `outputs/diagnostics/`. It is not required to reproduce the main experiment.

## Evaluation and validation

BLEU and chrF are computed at corpus level using SacreBLEU. METEOR is computed per sentence with NLTK's `wordpunct_tokenize` and averaged; English-specific stemming and WordNet synonym matching are disabled. All quality scores are reported on a 0–100 scale. Latency is measured per Ollama request with `time.perf_counter()` and includes any loading and prompt processing overhead.

**SacreBLEU signatures** (verified by scoring the saved main-run outputs):

```text
BLEU: nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrF: nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
```

Turkish is agglutinative: alternative suffixes can reduce word-level BLEU and exact-match METEOR even for adequate translations. Character-level chrF can preserve credit for shared substrings, but it is not a semantic metric.

Validation flags empty outputs, character length greater than three times the reference length, and repeated word-trigram ratio ≥ 0.5 (for outputs of at least ten words). These are heuristics, not definitive semantic quality judgments. Flagged outputs remain in the evaluation.

## Recorded main results (seed 42)

| Model | Temperature | BLEU | METEOR | chrF | Mean latency (s) |
|---|---:|---:|---:|---:|---:|
| Phi-4 Mini | 0.0 | 0.1023 | 6.6109 | 12.5574 | 11.3520 |
| Phi-4 Mini | 0.5 | 0.0588 | 5.6151 | 11.5067 | 13.4444 |
| Phi-4 Mini | 1.0 | 0.0456 | 4.2647 | 11.0767 | 14.7148 |
| Qwen3 Instruct | 0.0 | 13.5526 | 38.3456 | 47.3230 | 3.4458 |
| Qwen3 Instruct | 0.5 | 12.6600 | 38.3474 | 46.4166 | 3.0392 |
| Qwen3 Instruct | 1.0 | 11.9101 | 36.1698 | 45.5098 | 3.0616 |

Qwen3 scored higher and had lower latency for every tested temperature. Phi-4 Mini had 221/300 flagged outputs; Qwen3 had 0/300 under the selected heuristics. All 600 experiment keys were present and stored metrics matched recalculated metrics. Lower temperature concentrates sampling toward more likely tokens, while higher temperature permits more diverse choices. The observed BLEU and chrF decreases favor lower temperatures in this run; creativity was not measured directly. These findings describe this run, not universal model performance. A post-hoc 2×2 diagnostic experiment on the development sample found that increasing repeat_penalty from 1.0 to 1.1 improved Phi-4 Mini's scores; the main-run anomaly's root cause remains unresolved.

![Main experiment comparison](outputs/figures/main_comparison.png)

![Output length and anomalies](outputs/figures/output_anomalies.png)

## Output files

| File | Purpose |
|---|---|
| `preliminary_results.csv`, `preliminary_metrics.csv` | Preliminary translations and aggregate scores |
| `main_results.csv`, `main_metrics.csv` | 600 main translations and six aggregate metric rows |
| `validation_summary.csv`, `validation_anomalies.csv` | Aggregate checks and flagged records |
| `figures/main_comparison.png`, `figures/output_anomalies.png` | Result plots |
| `diagnostics/<run_id>/` | Optional diagnostic results |

Paths above are relative to `outputs/`.

## Reproducibility and limitations

Back up both `data/processed/` and `outputs/` before rerunning: the normal pipeline overwrites previous CSVs and figures. Preserve the original configuration and the verified local environment above. For future runs, record model digests (`ollama list`) and dependency versions alongside the results. A fixed seed supports reproducibility but does not guarantee identical inference across environments. To explore robustness, change both seed definitions in `data_preparation.py` and `model_config.py` (e.g. to 123), then execute the workflow again. Changing both seeds together does not isolate their separate effects. No second-seed results are claimed here.

The sample is limited to informational text and one language pair; the evaluation uses a single reference per source, surface-form metrics and one generation seed per setting. Potential training-data overlap, model-specific architecture differences and the unresolved Phi-4 generation anomalies limit generalization.

## References

- [NLLB Team (2024), Scaling neural machine translation to 200 languages](https://doi.org/10.1038/s41586-024-07335-x)
- [Papineni et al. (2002), BLEU](https://aclanthology.org/P02-1040/)
- [Banerjee and Lavie (2005), METEOR](https://aclanthology.org/W05-0909/)
- [Popović (2015), chrF](https://aclanthology.org/W15-3049/)
- [Phi-4 Mini Ollama tag](https://ollama.com/library/phi4-mini:3.8b) · [Qwen3 Instruct Ollama tag](https://ollama.com/library/qwen3:4b-instruct)
- [SacreBLEU](https://github.com/mjpost/sacrebleu) · [NLTK METEOR](https://www.nltk.org/api/nltk.translate.meteor_score.html) · [Ollama Python](https://github.com/ollama/ollama-python)
