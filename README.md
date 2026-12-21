# When LLMs Explain and Encoders Decide

Code and data for the paper *When LLMs Explain and Encoders Decide: Detecting Persuasion
Techniques in Multilingual News and Electoral Discourse*.

An LLM writes, for each text, a justification for each of the 23 persuasion techniques of
SemEval-2023 Task 3. A hybrid pipeline then decides with two BGE-M3 encoders: one reads the
text and the other the justifications, and the decision averages their logits.

## Citation

To be added upon publication.

## Repository structure

| Folder | Content |
|---|---|
| `data/` | Chilean corpora (presidential debate and X posts); SemEval-2023 is prepared locally |
| `prompts/` | Prompt of the LLM: instructions and technique blocks (23J and 1J) |
| `src/` | Data loading, models and metrics shared by the notebooks |
| `notebooks/00_data/` | Preparation of the SemEval-2023 files |
| `notebooks/01_llm/` | LLM annotation with justifications (23J: one per technique; 1J: a single one) |
| `notebooks/02_training/` | Training and evaluation on SemEval-2023: hybrid pipeline and single encoders |
| `notebooks/03_transfer/` | Transfer of the trained models to the Chilean corpora |
| `figures/` | Diagram of the hybrid pipeline |

## Data

- **SemEval-2023 Task 3** (subtask 3, paragraph level). The data cannot be redistributed.
  Obtain them from the task organizers and run `notebooks/00_data/prepare_semeval.ipynb`,
  which writes `data/semeval/{train,dev,test}.csv`.
- **Presidential debate** (`data/chile_debate/debate.csv`): 176 interventions from the 2025
  Chilean presidential debate, with the speaker, the text and the 23 techniques.
- **X posts** (`data/chile_x/x.csv`): 690 posts by Chilean presidential candidates. Following
  X's terms, only post IDs, usernames and labels are released; the `text` column is empty.
  The texts must be retrieved through the official X API using the released post IDs.

## Reproduction

The notebooks are run in this order. Each one writes its outputs to `results/` (and the
trained models to `models/`), which the next ones read.

1. `00_data/prepare_semeval.ipynb`: SemEval-2023 files.
2. `01_llm/llm_23j.ipynb`: LLM justifications for each dataset (`semeval_train`,
   `semeval_dev`, `semeval_test`, `debate`, `x`). Requires an OpenRouter API key in the
   environment variable `OPENROUTER_API_KEY`.
3. `02_training/train_hybrid.ipynb` and `02_training/train_encoder.ipynb`: training on
   train + dev and evaluation on the official test set. Requires a GPU.
4. `03_transfer/transfer.ipynb`: transfer to the debate and the X posts. Requires the texts
   of the X posts.

## License

The code is released under the MIT License. The datasets are subject to their own terms:
SemEval-2023 Task 3 and X content are not redistributed here.
