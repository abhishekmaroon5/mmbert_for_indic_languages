import os
import argparse
from transformers import AutoTokenizer, AutoModelForMaskedLM, Trainer, TrainingArguments
from datasets import load_dataset
import torch
from src.config import MODEL_CHECKPOINT, OUTPUT_DIR, BATCH_SIZE, EPOCHS, LR, MAX_SEQ_LEN

def make_dataset(path, split='train'):
    # user should prepare a dataset in text or jsonl
    return load_dataset('text', data_files={split: path})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-file', type=str, required=False, help='path to training data')
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_CHECKPOINT)

    # Placeholder dataset loading; replace with proper dataset preprocessing
    if args.train_file:
        ds = make_dataset(args.train_file, split='train')
    else:
        print('No train file provided. Exiting.')
        return

    def tokenize_fn(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=MAX_SEQ_LEN)

    ds = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names['train'])
    ds.set_format(type='torch')

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LR,
        save_total_limit=3,
        fp16=torch.cuda.is_available(),
        logging_steps=100
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds['train']
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)

if __name__ == '__main__':
    main()
