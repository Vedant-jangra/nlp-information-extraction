import numpy as np
from transformers import AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
from seqeval.metrics import classification_report

# We import the variables we defined in the previous step
from ner_data_prep import model_checkpoint, label_list, id2label, label2id, tokenizer, tokenize_and_align_labels

def initialize_and_train_model(tokenized_datasets):
    # 1. Load the pre-trained model and configure it for token classification (NER)
    model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
    )

    # 2. Define training hyperparameters
    training_args = TrainingArguments(
        output_dir="./mil-ner-model",
        learning_rate=2e-5,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=1,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    # 3. Define how we calculate our evaluation metrics during training
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        # Remove ignored index (-100) from both predictions and labels
        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        # Use seqeval to calculate precision, recall, and F1
        results = classification_report(true_labels, true_predictions, output_dict=True)
        return {
            "f1": results["weighted avg"]["f1-score"]
        }

    # 4. Initialize the Trainer API
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"].select(range(2)),
        eval_dataset=tokenized_datasets["validation"].select(range(2)),
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 5. Start the fine-tuning process
    print("Starting training...")
    trainer.train()
    
    print("Model and Trainer initialized successfully. Ready for annotated data.")
    return trainer

if __name__ == "__main__":
    import traceback
    try:
        from datasets import load_dataset

        print("Loading synthetic datasets...")
        # Load the JSONL files we generated
        raw_datasets = load_dataset("json", data_files={
            "train": "data/train.jsonl",
            "validation": "data/validation.jsonl"
        })

        print("Tokenizing and aligning labels...")
        # Apply the tokenization function to all splits in the dataset
        tokenized_datasets = raw_datasets.map(
            tokenize_and_align_labels,
            batched=True,
            remove_columns=raw_datasets["train"].column_names
        )

        initialize_and_train_model(tokenized_datasets)
    except Exception as e:
        with open("training_error.log", "w") as f:
            f.write(traceback.format_exc())
        print(f"Error occurred: {e}")

