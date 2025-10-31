import sys
import torch
import logging
import os
import signal
import json
from datetime import datetime
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)

from sklearn.metrics import accuracy_score
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import numpy as np
import torch.nn as nn

FALSE_RATIO = 0.2  # Ratio of False samples (0-1)
USE_WEIGHTED_LOSS = True  # Toggle for weighted/unweighted trainer

# Global variables for logging
logger = None
initial_loss = None
lowest_loss = float('inf')
log_file_path = None

def setup_logging():
    """Setup logging with timestamp-based filename"""
    global logger, log_file_path
    
    # Create train_logs directory if it doesn't exist
    os.makedirs("train_logs", exist_ok=True)
    
    # Create timestamped log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = f"train_logs/train_{timestamp}.log"
    
    # Setup logger
    logger = logging.getLogger('TrainingLogger')
    logger.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler(log_file_path)
    file_handler.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def signal_handler(signum, frame):
    """Handle Ctrl+C interruption gracefully"""
    global logger, initial_loss, lowest_loss
    
    if logger:
        logger.info("=" * 50)
        logger.info("TRAINING INTERRUPTED BY USER (Ctrl+C)")
        logger.info(f"Initial loss: {initial_loss}")
        logger.info(f"Lowest loss achieved: {lowest_loss}")
        logger.info(f"Log saved to: {log_file_path}")
        logger.info("=" * 50)
    
    print("\nTraining interrupted. Logs saved.")
    sys.exit(0)

def tokenize_function(examples):
    return tokenizer(
        examples["prompt"], 
        truncation=True, 
        padding=True,
        max_length=512
    )

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=-1)
    return {"accuracy": accuracy_score(labels, predictions)}

class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        global initial_loss, logger
        
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        if self.class_weights is not None:
            # Create weighted cross entropy loss - used for both training and evaluation
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
            loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        else:
            # Use default loss
            loss = outputs.loss
        
        # Track initial loss from training
        current_loss = loss.item()
        if initial_loss is None:
            initial_loss = current_loss
            if logger:
                logger.info(f"Initial loss recorded: {initial_loss:.6f}")
            
        return (loss, outputs) if return_outputs else loss
    
    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        """
        Override evaluation loop to track eval loss for lowest loss
        """
        global lowest_loss, logger
        
        result = super().evaluation_loop(
            dataloader=dataloader,
            description=description, 
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix
        )
        
        # Track evaluation loss for lowest loss
        eval_loss_key = f"{metric_key_prefix}_loss"
        if eval_loss_key in result.metrics:
            current_eval_loss = result.metrics[eval_loss_key]
            if current_eval_loss < lowest_loss:
                lowest_loss = current_eval_loss
                if logger:
                    logger.info(f"New lowest eval loss: {lowest_loss:.6f}")
        
        return result

def balance_dataset(dataset, false_ratio):
    """Balance dataset to specified False ratio."""
    labels = np.array(dataset['labels'])
    
    true_count = np.sum(labels == 1)
    false_count = np.sum(labels == 0)
    
    print(f"  Original distribution - True: {true_count}, False: {false_count}")
    
    if true_count == 0 or false_count == 0:
        print("  Warning: One class has 0 samples, skipping balancing")
        return dataset
    

    true_ratio = 1.0 - false_ratio
    
    max_possible_false = int(true_count * false_ratio / true_ratio)
    max_possible_true = int(false_count * true_ratio / false_ratio)
    
    if max_possible_false <= false_count:
        target_false = max_possible_false
        target_true = true_count
    else:
        target_false = false_count
        target_true = max_possible_true
    
    true_indices = np.where(labels == 1)[0]
    false_indices = np.where(labels == 0)[0]
    
    np.random.seed(67)
    selected_true = np.random.choice(true_indices, min(target_true, len(true_indices)), replace=False)
    selected_false = np.random.choice(false_indices, min(target_false, len(false_indices)), replace=False)
    
    balanced_indices = np.concatenate([selected_true, selected_false])
    np.random.shuffle(balanced_indices)
    
    balanced_dataset = dataset.select(balanced_indices.tolist())
    
    actual_false_ratio = target_false / (target_true + target_false)
    print(f"New distribution \n True: {target_true}, False: {target_false} (False ratio: {actual_false_ratio:.3f})")
    return balanced_dataset

def main():
    global logger
    
    # Setup logging and signal handler
    logger = setup_logging()
    signal.signal(signal.SIGINT, signal_handler)
    
    if len(sys.argv) < 2:
        print("Usage: python train.py <input_file> [max_samples]")
        sys.exit(1)
    
    input_file = sys.argv[1]
    max_samples = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    # Log script contents and parameters
    logger.info("=" * 50)
    logger.info("TRAINING SESSION STARTED")
    logger.info("=" * 50)
    logger.info(f"Input file: {input_file}")
    logger.info(f"Max samples: {max_samples}")
    logger.info(f"False ratio: {FALSE_RATIO}")
    logger.info(f"Weighted loss: {USE_WEIGHTED_LOSS}")
    
    # Log current script contents
    try:
        with open(__file__, 'r') as f:
            script_content = f.read()
        logger.info("=" * 30 + " SCRIPT CONTENTS " + "=" * 30)
        logger.info(script_content)
        logger.info("=" * 77)
    except Exception as e:
        logger.warning(f"Could not log script contents: {e}")
    
    df = pd.read_csv(input_file)
    logger.info(f"Loaded {len(df)} samples from {input_file}")
    print(f"Loaded {len(df)} samples from {input_file}")

    dataset = load_dataset('csv', data_files={'train': input_file})['train']

    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
        print(f"Using {max_samples} samples.")

    train_test = dataset.train_test_split(test_size=0.2, seed=67)
    val_test = train_test['test'].train_test_split(test_size=0.5, seed=67)

    train_dataset = train_test['train'] # 80%
    val_dataset = val_test['train'] # 10%
    test_dataset = val_test['test'] # 10%

    print(f"Train: {len(train_dataset)}, Validation: {len(val_dataset)}, Test: {len(test_dataset)}")

    model_name = "answerdotai/ModernBERT-base"
    global tokenizer 
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2,
        id2label={0: "False", 1: "True"},
        label2id={"False": 0, "True": 1}
    )

    train_dataset = train_dataset.map(tokenize_function, batched=True)
    val_dataset = val_dataset.map(tokenize_function, batched=True)
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    
    def convert_labels(examples):
        labels = []
        for label in examples["can_answer"]:
            if isinstance(label, bool):
                labels.append(int(label))
            else:
                labels.append(int(label))
                print(f"Warning: Non-boolean label found >:(")
        return {"labels": labels}

    train_dataset = train_dataset.map(convert_labels, batched=True)
    val_dataset = val_dataset.map(convert_labels, batched=True)
    test_dataset = test_dataset.map(convert_labels, batched=True)
    
    if FALSE_RATIO is not None:
        train_dataset = balance_dataset(train_dataset, FALSE_RATIO)
        val_dataset = balance_dataset(val_dataset, FALSE_RATIO)
        test_dataset = balance_dataset(test_dataset, FALSE_RATIO)

    # Calculate class weights for weighted cross entropy loss (if enabled)
    class_weights = None
    if USE_WEIGHTED_LOSS:
        train_labels = np.array(train_dataset['labels'])
        unique_labels = np.unique(train_labels)
        class_weights_array = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
        class_weights = torch.tensor(class_weights_array, dtype=torch.float)
        print(f"Using weighted loss - Class weights: False (0): {class_weights[0]:.3f}, True (1): {class_weights[1]:.3f}")
    else:
        print("Using standard (unweighted) cross entropy loss")

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    training_args = TrainingArguments(
        output_dir="./modernbert-finetuned",
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=4e-6,
        weight_decay=0.01,                      # stronger regularization
        lr_scheduler_type="cosine",
        warmup_ratio=0.15,
        max_grad_norm=5,
        logging_steps=100,
        report_to=None,
        seed=67,
        
    )


    # Use WeightedTrainer if weighted loss is enabled, otherwise use standard Trainer
    if USE_WEIGHTED_LOSS:
        trainer = WeightedTrainer(
            class_weights=class_weights,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            # callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.0)]
        )
    else:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
            # callbacks=[EarlyStoppingCallback(early_stopping_patience=2, early_stopping_threshold=0.0)]
        )

    logger.info("Starting training...")
    print("Starting training...")
    
    try:
        trainer.train()
        
        test_results = trainer.evaluate(eval_dataset=test_dataset)
        test_accuracy = test_results['eval_accuracy']
        test_loss = test_results['eval_loss']
        
        logger.info(f"Test accuracy: {test_accuracy:.4f}")
        logger.info(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test loss: {test_loss:.4f}")

        trainer.save_model("./modernbert-finetuned")
        
        # Final logging summary
        logger.info("=" * 50)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info(f"Initial loss: {initial_loss}")
        logger.info(f"Lowest loss achieved: {lowest_loss}")
        logger.info(f"Final test accuracy: {test_accuracy:.4f}")
        logger.info(f"Final test loss: {test_loss:.4f}")
        logger.info("Model saved to ./modernbert-finetuned")
        logger.info(f"Log saved to: {log_file_path}")
        logger.info("=" * 50)
        
        print("Complete! Model saved to ./modernbert-finetuned")
        
    except Exception as e:
        logger.error(f"Training failed with error: {str(e)}")
        logger.info(f"Initial loss: {initial_loss}")
        logger.info(f"Lowest loss achieved: {lowest_loss}")
        logger.info(f"Log saved to: {log_file_path}")
        raise

if __name__ == "__main__":
    main()

