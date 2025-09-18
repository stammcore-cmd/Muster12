import json
import os
import torch
from PIL import Image
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from torch.utils.data import Dataset, Subset
import numpy as np
from evaluate import load
from typing import Dict, Any
import pandas as pd
import logging
import types
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    try:
        print("GPU count:", torch.cuda.device_count())
        print("Device 0 name:", torch.cuda.get_device_name(0))
        print("Device 0 properties:", torch.cuda.get_device_properties(0))
    except Exception as e:
        print("Error querying device properties:", repr(e))

# Test model loading
try:
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base",
        ignore_mismatched_sizes=True,
        device_map=None,
    )
    print("Model loaded on CPU OK. First param device:", next(model.parameters()).device)

    if torch.cuda.is_available():
        try:
            model.to("cuda")
            print("Move to GPU succeeded.")
        except Exception as e:
            print("Move to GPU failed:", repr(e))
            torch.cuda.empty_cache()

    del model  # Clean up test model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

except Exception as e:
    print("Model load FAILED:", repr(e))


with open('Training_layoutLMV3.json', 'r') as f:
    json_data = json.load(f)
    print("Loaded data with", len(json_data), "samples")

images_dir = 'images'
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)

class ImprovedMedicalFormDataset(Dataset):
    def __init__(self, json_data, images_dir, processor, max_length=512):
        """Improved dataset with better bbox handling and label processing"""
        self.data = json_data
        self.images_dir = images_dir
        self.processor = processor
        self.max_length = max_length

        # Create comprehensive label mapping
        self.label_list = self.get_unique_labels()
        self.label2id = {label: i for i, label in enumerate(self.label_list)}
        self.id2label = {i: label for label, i in self.label2id.items()}

        print(f"Found {len(self.label_list)} unique labels: {self.label_list}")
        print(f"Label mapping: {self.label2id}")

    def get_unique_labels(self):
        """Extract all unique labels from the dataset"""
        labels = set(['O'])  # Always include 'O' for outside/background
        for item in self.data:
            for annotation in item['annotations']:
                labels.add(annotation['label'])
        return sorted(list(labels))

    def __len__(self):
        return len(self.data)

    def normalize_box_coordinates(self, box, img_w, img_h):
        """
        Improved box coordinate normalization to LayoutLMv3 format [0, 1000]
        Handles multiple input formats robustly
        """
        x0, y0, x1, y1 = box

        # Determine coordinate format based on values
        max_coord = max(abs(x0), abs(y0), abs(x1), abs(y1))

        if max_coord <= 1.0:
            # Normalized coordinates [0, 1] - convert to pixels first
            x0_px, y0_px = x0 * img_w, y0 * img_h
            x1_px, y1_px = x1 * img_w, y1 * img_h
        elif max_coord <= 100.0:
            # Percentage coordinates [0, 100] - convert to pixels
            x0_px, y0_px = (x0 / 100.0) * img_w, (y0 / 100.0) * img_h
            x1_px, y1_px = (x1 / 100.0) * img_w, (y1 / 100.0) * img_h
        else:
            # Already in pixel coordinates
            x0_px, y0_px, x1_px, y1_px = x0, y0, x1, y1

        # Ensure proper ordering (x0 <= x1, y0 <= y1)
        x_min, x_max = min(x0_px, x1_px), max(x0_px, x1_px)
        y_min, y_max = min(y0_px, y1_px), max(y0_px, y1_px)

        # Convert to LayoutLMv3 coordinate system [0, 1000]
        x0_norm = max(0, min(1000, int((x_min / img_w) * 1000)))
        y0_norm = max(0, min(1000, int((y_min / img_h) * 1000)))
        x1_norm = max(0, min(1000, int((x_max / img_w) * 1000)))
        y1_norm = max(0, min(1000, int((y_max / img_h) * 1000)))

        # Ensure x1 > x0 and y1 > y0 (avoid zero-area boxes)
        if x1_norm == x0_norm:
            x1_norm = min(1000, x0_norm + 1)
        if y1_norm == y0_norm:
            y1_norm = min(1000, y0_norm + 1)

        return [x0_norm, y0_norm, x1_norm, y1_norm]

    def __getitem__(self, idx):
        item = self.data[idx]

        # Load image
        image_path = os.path.join(self.images_dir, item['file_name'])
        try:
            image = Image.open(image_path).convert('RGB')
            img_w, img_h = image.size
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            raise

        # Extract and process annotations
        words = []
        boxes = []
        labels = []

        for annotation in item['annotations']:
            text = annotation['text'].strip()
            if not text:  # Skip empty text
                continue

            words.append(text)

            # Process bounding box
            box = annotation['box']
            normalized_box = self.normalize_box_coordinates(box, img_w, img_h)
            boxes.append(normalized_box)

            # Map label to ID
            label = annotation['label']
            if label not in self.label2id:
                logger.warning(f"Unknown label '{label}' found, mapping to 'O'")
                labels.append(self.label2id['O'])
            else:
                labels.append(self.label2id[label])

        if not words:  # Handle empty annotations
            logger.warning(f"No valid annotations found for {item['file_name']}")
            words = ["[EMPTY]"]
            boxes = [[0, 0, 100, 100]]
            labels = [self.label2id['O']]

        # Process with LayoutLMv3Processor
        try:
            encoding = self.processor(
                image,
                words,
                boxes=boxes,
                word_labels=labels,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )

            # Remove batch dimension
            for key in encoding:
                encoding[key] = encoding[key].squeeze()

            return encoding

        except Exception as e:
            logger.error(f"Error processing sample {idx} ({item['file_name']}): {e}")
            logger.error(f"Words: {words}")
            logger.error(f"Boxes: {boxes}")
            logger.error(f"Labels: {labels}")
            raise

class ImprovedDataCollator:
    """Improved data collator with robust error handling"""

    def __init__(self, tokenizer, padding=True, max_length=None, return_tensors="pt"):
        self.tokenizer = tokenizer
        self.padding = padding
        self.max_length = max_length
        self.return_tensors = return_tensors

    def __call__(self, features):
        batch = {}

        # Process each field
        for key in features[0].keys():
            values = [feature[key] for feature in features]

            if key == 'bbox':
                # Special handling for bounding boxes
                processed_boxes = []
                for bbox in values:
                    if isinstance(bbox, torch.Tensor):
                        bbox_np = bbox.cpu().numpy()
                    else:
                        bbox_np = np.array(bbox)

                    # Validate and fix boxes
                    bbox_np = np.clip(bbox_np, 0, 1000).astype(np.int32)
                    processed_boxes.append(torch.tensor(bbox_np, dtype=torch.long))

                batch[key] = torch.stack(processed_boxes, dim=0)

            elif key in ['input_ids', 'attention_mask', 'labels']:
                batch[key] = torch.stack(values, dim=0)

            elif key == 'pixel_values':
                batch[key] = torch.stack(values, dim=0)

            else:
                try:
                    batch[key] = torch.stack(values, dim=0)
                except:
                    batch[key] = values

        return batch

def create_model(num_labels, id2label, label2id):
    """Create model with proper initialization"""
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        "microsoft/layoutlmv3-base",
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )
    return model

def compute_metrics(eval_pred):
    """Improved metrics computation"""
    predictions, labels = eval_pred

    # Convert logits to predictions if necessary
    if predictions.ndim == 3:
        predictions = np.argmax(predictions, axis=-1)

    # Flatten predictions and labels
    predictions = predictions.flatten()
    labels = labels.flatten()

    # Remove ignored tokens (-100)
    mask = labels != -100
    if mask.sum() == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    y_true = labels[mask]
    y_pred = predictions[mask]

    # Calculate metrics
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    accuracy = accuracy_score(y_true, y_pred)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy)
    }

def validate_dataset_sample(dataset, sample_idx=0):
    """Validate a single dataset sample"""
    print(f"\n=== Validating sample {sample_idx} ===")
    sample = dataset[sample_idx]

    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: shape={value.shape}, dtype={value.dtype}")
            if key == 'bbox':
                bbox_min = torch.min(value).item()
                bbox_max = torch.max(value).item()
                print(f"  bbox range: [{bbox_min}, {bbox_max}]")
                if bbox_min < 0 or bbox_max > 1000:
                    print(f"  WARNING: bbox values outside [0, 1000] range!")
        else:
            print(f"{key}: {type(value)}")

    return sample

def train_model():
    """Train the model with specified configuration"""

    print("="*60)
    print("TRAINING LAYOUTLMV3 MODEL - MEDICAL FORMS")
    print("="*60)

    # Create dataset
    dataset = ImprovedMedicalFormDataset(json_data, images_dir, processor)

    # Validate first sample
    validate_dataset_sample(dataset, 0)

    # 85-15 split for training
    total_samples = len(dataset)
    train_size = int(0.85 * total_samples)
    val_size = total_samples - train_size

    train_indices = list(range(train_size))
    val_indices = list(range(train_size, total_samples))

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    print(f"Dataset ready with {len(dataset.label_list)} labels: {dataset.label_list}")
    print(f"Training set: {len(train_dataset)} samples")
    print(f"Validation set: {len(val_dataset)} samples")

    # Create model
    model = create_model(
        num_labels=len(dataset.label_list),
        id2label=dataset.id2label,
        label2id=dataset.label2id
    )

    # Training arguments - Configure as needed
    training_args = TrainingArguments(
        output_dir="./layoutlmv3_medical_forms",
        num_train_epochs=10,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-6,
        weight_decay=0.001,
        warmup_ratio=0.32,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to=None,
        save_total_limit=3,
    )

    print(f"Training Configuration:")
    print(f"  Epochs: {training_args.num_train_epochs}")
    print(f"  Batch Size: {training_args.per_device_train_batch_size}")
    print(f"  Learning Rate: {training_args.learning_rate}")
    print(f"  Weight Decay: {training_args.weight_decay}")
    print(f"  Warmup Ratio: {training_args.warmup_ratio}")
    print(f"  Output Directory: {training_args.output_dir}")

    # Data collator
    data_collator = ImprovedDataCollator(tokenizer=processor.tokenizer)

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=processor.tokenizer,
    )

    print("\nStarting training...")
    print(f"Model will be saved at every epoch in: {training_args.output_dir}")

    try:
        # Train
        trainer.train()

        # Final evaluation
        print("\n" + "="*50)
        print("FINAL EVALUATION")
        print("="*50)
        eval_results = trainer.evaluate()

        print(f"Final F1 Score: {eval_results.get('eval_f1', 0.0):.4f}")
        print(f"Final Precision: {eval_results.get('eval_precision', 0.0):.4f}")
        print(f"Final Recall: {eval_results.get('eval_recall', 0.0):.4f}")
        print(f"Final Accuracy: {eval_results.get('eval_accuracy', 0.0):.4f}")
        print(f"Final Loss: {eval_results.get('eval_loss', float('inf')):.4f}")

        # Save the final model
        final_model_path = "./layoutlmv3_final_model"
        trainer.save_model(final_model_path)
        processor.save_pretrained(final_model_path)

        print(f"\nTraining completed successfully!")
        print(f"Final model saved to: {final_model_path}")

        return trainer, eval_results

    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise

# Disable wandb
import wandb
wandb.init(mode="disabled")

# Run training
if __name__ == "__main__":
    print("Starting LayoutLMv3 training for medical forms...")
    trainer, final_results = train_model()
    print("Training pipeline completed!")