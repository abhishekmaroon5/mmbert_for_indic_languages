import argparse
from transformers import AutoTokenizer, AutoModelForMaskedLM, pipeline
from src.config import MODEL_CHECKPOINT, MAX_SEQ_LEN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', type=str, help='Input text for demo', required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_CHECKPOINT)
    # For embeddings/retrieval use sentence-transformers or model.forward to get token embeddings.
    fill = pipeline('fill-mask', model=model, tokenizer=tokenizer)
    print(fill(args.text))

if __name__ == '__main__':
    main()
