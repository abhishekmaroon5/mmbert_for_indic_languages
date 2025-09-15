# mmbert_for_indic_languages

Small starter repo to adapt mmBERT for Indic languages (fine-tuning, evaluation, and demo).
This scaffold includes:
- data/ : place to put Indic datasets
- src/ : training and inference scripts (skeletons)
- notebooks/ : analysis and evaluation notebooks
- models/ : place for checkpoints
- requirements.txt and basic LICENSE

## Quickstart
1. Create a Python environment:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Put your Indic datasets under `data/` (examples in `data/README.md`).
3. Adapt `src/config.py` for paths and model checkpoint, then run:
   ```
   python src/train.py --config src/config.py
   ```
4. Evaluate / infer with `src/infer.py`.

## Notes
- This repo is a scaffold. Replace model checkpoint paths with the mmBERT checkpoint you want to use (or a multilingual encoder like XLM-R / ModernBERT).
- See the mmBERT paper for training strategies: inverse mask scheduling and annealed language learning.

## What’s included (quick glance)

- `README.md` (quickstart + notes)
- `src/` (train.py, infer.py, config.py, utils)
- `data/` (README + a tiny Hindi example)
- `notebooks/` (analysis.ipynb)
- `requirements.txt`, `LICENSE`, `.gitignore`, `CONTRIBUTING.md`

## Next steps I can help with (pick any):

- Hook up a Hugging Face mmBERT checkpoint and prepare a fine-tuning script for classification / NER.
- Add a script to build sentence embeddings + run FAISS retrieval for Indic languages.
- Create a short GitHub Actions workflow to run tests and linting.
- Make a concise CONTRIBUTING guide for dataset formatting and evaluation.
