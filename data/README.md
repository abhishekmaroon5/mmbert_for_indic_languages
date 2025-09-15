Place Indic datasets here. Suggested structure:
data/
  |- hindi/
      |- train.jsonl
      |- dev.jsonl
  |- bengali/
  |- tamil/
Each JSONL line should be a JSON object. Examples:
- For classification: { "text": "...", "label": "POSITIVE" }
- For NER (CoNLL-style): {"tokens": [...], "labels": [...]}
- For retrieval: use TSV with 'id\ttext' or store as JSONL with id/text fields.
