"""
trainer.py

Provides the Trainer class to manage the training and evaluation pipeline for the base model
and LoRA adapters. Handles dataset batching, optimizer, validation, loss computation,
logging, and checkpointing.
"""

import os
import math
from typing import Dict, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup
from tqdm import tqdm
from torchmetrics.functional import perplexity

class Trainer:
    """A class to train the transformer model and handle LoRA adapter fine-tuning."""

    def __init__(self, model: Any, data: Dict[str, Any], config: Dict[str, Any]):
        """
        Initializes the trainer with the given model, dataset, and configuration.

        Args:
            model (Model): An instance of the Model class.
            data (dict): A dictionary containing train, validation, and test datasets.
            config (dict): Configuration dictionary parsed from config.yaml.
        """
        self.model = model
        self.train_data = data['train']
        self.val_data = data['validation']
        self.test_data = data['test']
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # device_map="auto" handles placement; only move manually when not using it
        if not torch.cuda.is_available():
            self.model.model.to(self.device)

        # Optimizer Configuration (filter to trainable params only for PEFT compatibility)
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, self.model.model.parameters()),
            lr=self.config["training"]["learning_rate"],
            betas=(self.config["training"]["optimizer"]["beta1"], self.config["training"]["optimizer"]["beta2"]),
            weight_decay=self.config["training"]["optimizer"]["weight_decay"]
        )

        # Scheduler Configuration
        self.scheduler = None  # Scheduled later after determining total steps

        # Precision setting
        self.mixed_precision = self.config["training"]["precision"] in ["bfloat16", "float16"]
        self.grad_accumulation_steps = self.config["training"]["gradient_accumulation_steps"]
        self.gradient_clipping = self.config["training"]["gradient_clipping"]

        self.train_dataloader = None
        self.val_dataloader = None
        self.loss_fn = nn.CrossEntropyLoss()

        # Logging and checkpoint paths
        self.global_model_checkpoint = os.path.join(self.config["data"].get("base_model_path"), "global_model.pt")
        self.adapter_checkpoint_dir = os.path.join(self.config["data"].get("base_model_path"), "adapters")
        os.makedirs(self.adapter_checkpoint_dir, exist_ok=True)

    def _prepare_dataloaders(self):
        """
        Prepare DataLoader objects for train and validation datasets.

        Returns:
            None
        """
        batch_size = self.config["training"]["batch_size"]

        def create_dataloader(split_data):
            return DataLoader(
                split_data,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=self._collate_fn,
                num_workers=4,
                pin_memory=True
            )

        self.train_dataloader = create_dataloader(self.train_data)
        self.val_dataloader = create_dataloader(self.val_data)

    def _collate_fn(self, batch):
        """
        Custom collate function for dynamic batching of sequences.

        Args:
            batch (list): List of data samples from the DataLoader.

        Returns:
            Dict[str, torch.Tensor]: Batch tensors including inputs and labels.
        """
        inputs = [item['input_ids'] for item in batch]
        labels = [item['labels'] for item in batch]

        # Pad sequences to the maximum length in the batch
        max_length = max([len(seq) for seq in inputs])
        pad_id = self.model.tokenizer.pad_token_id if self.model.tokenizer.pad_token_id is not None else self.model.tokenizer.eos_token_id
        inputs_padded = [
            seq + [pad_id] * (max_length - len(seq))
            for seq in inputs
        ]
        labels_padded = [
            seq + [-100] * (max_length - len(seq))  # Mask padded labels to ignore them during loss computation
            for seq in labels
        ]

        return {
            "input_ids": torch.tensor(inputs_padded, dtype=torch.long, device=self.device),
            "labels": torch.tensor(labels_padded, dtype=torch.long, device=self.device)
        }

    def train(self) -> None:
        """
        Conduct training for the base model and fine-tune LoRA adapters per cluster.

        Returns:
            None
        """
        self._prepare_dataloaders()  # Prepare dataloaders

        # Determine total steps for scheduler
        num_training_steps = len(self.train_dataloader) * self.config["training"]["max_epochs"]
        warmup_steps = int(num_training_steps * 0.1)

        # Initialize the scheduler
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_training_steps)

        # Training loop for the global model (without adapters)
        print("Starting global base model training...")
        for epoch in range(self.config["training"]["max_epochs"]):
            self.model.model.train()
            epoch_loss = 0
            for step, batch in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {epoch + 1}/{self.config['training']['max_epochs']}")):
                # Forward pass
                outputs = self.model.model(input_ids=batch['input_ids'], labels=batch['labels'])
                loss = outputs.loss
                epoch_loss += loss.item()

                # Backward pass
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.model.parameters(), self.gradient_clipping)

                # Optimizer step (considering gradient accumulation)
                if (step + 1) % self.grad_accumulation_steps == 0 or (step + 1 == len(self.train_dataloader)):
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()

            # Evaluate on validation set
            val_metrics = self.evaluate_valid()
            val_perplexity = val_metrics["perplexity"]
            print(f"Epoch {epoch + 1}: Train Loss: {epoch_loss / len(self.train_dataloader):.4f}, Validation Perplexity: {val_perplexity:.4f}")

            # Early stopping
            if epoch > 0 and val_perplexity > prev_perplexity:
                patience_count += 1
                if patience_count >= self.config["training"].get("patience", 3):  # Default patience threshold
                    print("Early stopping triggered.")
                    break
            else:
                patience_count = 0
                prev_perplexity = val_perplexity

            # Save checkpoint
            self.save_checkpoint(model_type="global", epoch=epoch + 1)

        # Fine-tune each LoRA adapter
        clusters = self.config["evaluation"]["simulated_users"]["num_clusters"]
        self.train_lora_adapters(clusters)

    def train_lora_adapters(self, clusters: int) -> None:
        """
        Fine-tune LoRA adapters for individual clusters.

        Args:
            clusters (int): Number of clusters (user groups) to train LoRA adapters for.

        Returns:
            None
        """
        print("Starting LoRA adapter fine-tuning...")
        for cluster_idx in range(clusters):
            print(f"Fine-tuning LoRA adapter for cluster {cluster_idx}...")

            # Create subset DataLoader for cluster
            cluster_data = self.train_data.filter(lambda example: example['cluster'] == cluster_idx)
            cluster_dataloader = DataLoader(
                cluster_data,
                batch_size=self.config["training"]["batch_size"],
                shuffle=True,
                collate_fn=self._collate_fn,
                num_workers=4,
            )

            # Add LoRA adapter and train
            adapter_params = {
                "rank": self.config["model"]["adapter"]["rank"],
                "alpha": self.config["model"]["adapter"]["alpha"],
                "target_modules": self.config["model"]["adapter"].get("target_modules", ["q_proj", "v_proj"]),
            }
            self.model.add_lora_adapter(adapter_params)

            print(f"Training cluster {cluster_idx} adapter...")
            self._train_model_with_adapter(cluster_dataloader, cluster_idx)

            # Save trained adapter (PEFT saves to a directory)
            adapter_save_path = os.path.join(self.adapter_checkpoint_dir, f"adapter_cluster_{cluster_idx}")
            self.model.save_adapter(adapter_save_path)

    def _train_model_with_adapter(self, dataloader: DataLoader, cluster_idx: int) -> None:
        """
        Conduct adapter-specific training using the cluster's data loader.

        Args:
            dataloader (DataLoader): Cluster-specific data loader.
            cluster_idx (int): Identifier for the user cluster being trained.

        Returns:
            None
        """
        self.model.model.train()
        trainable_params = list(filter(lambda p: p.requires_grad, self.model.model.parameters()))
        optimizer = AdamW(trainable_params, lr=self.config["training"]["learning_rate"])
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_training_steps=len(dataloader) * self.config["training"]["max_epochs"],
            num_warmup_steps=int(len(dataloader) * 0.1)
        )

        for epoch in range(self.config["training"]["max_epochs"]):
            epoch_loss = 0
            for step, batch in enumerate(tqdm(dataloader, desc=f"Training LoRA Cluster {cluster_idx} Epoch {epoch + 1}")):
                outputs = self.model.model(input_ids=batch['input_ids'], labels=batch['labels'])
                loss = outputs.loss
                epoch_loss += loss.item()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, self.gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            print(f"Cluster {cluster_idx} Epoch {epoch + 1}: Loss: {epoch_loss / len(dataloader):.4f}")

    def evaluate_valid(self) -> Dict[str, float]:
        """
        Evaluate the validation set and calculate metrics.

        Returns:
            Dict[str, float]: Validation performance metrics containing perplexity and ABC music-specific statistics.
        """
        self.model.model.eval()
        val_loss = 0
        num_tokens = 0
        with torch.no_grad():
            for batch in self.val_dataloader:
                outputs = self.model.model(input_ids=batch['input_ids'], labels=batch['labels'])
                val_loss += outputs.loss.item() * batch['input_ids'].size(0)
                num_tokens += batch['input_ids'].size(0)

        # Compute perplexity
        val_perplexity = perplexity(torch.tensor([val_loss]), torch.tensor([num_tokens]))
        return {"perplexity": val_perplexity.item()}

    def save_checkpoint(self, model_type: str, epoch: int) -> None:
        """
        Save the current model state as a checkpoint.

        Args:
            model_type (str): Type of model ("global" or "adapter").
            epoch (int): Current epoch number.

        Returns:
            None
        """
        base_model_path = self.config["data"].get("base_model_path", "./model_checkpoints")
        checkpoint_dir = base_model_path if model_type == "global" else self.adapter_checkpoint_dir
        checkpoint_path = os.path.join(checkpoint_dir, f"{model_type}_epoch_{epoch}")
        os.makedirs(checkpoint_path, exist_ok=True)
        self.model.model.save_pretrained(checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
