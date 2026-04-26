"""
dataset_loader.py

This module implements the DatasetLoader class, which is responsible for downloading,
loading, preprocessing, tokenizing, and splitting the ABC music dataset (`tglcourse/abc_tunes`).
Uses ChatMusician's tokenizer and instruction-following chat format.
"""

import os
import numpy as np
from typing import Tuple, Dict, Any
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict, load_dataset
import torch
import random


class DatasetLoader:
    def __init__(self, config: Dict[str, Any]):
        """Initialize the DatasetLoader with configuration parameters.

        Args:
            config (dict): Configuration containing dataset, tokenizer, and train-test split details.
        """
        self.config = config
        self.dataset = {}
        self.tokenizer = None
        self.tokenizer_path = os.path.join("artifacts", "tokenizer")
        self.processed_data_path = os.path.join("artifacts", "processed_data")

        # Ensure directories exist
        os.makedirs(self.tokenizer_path, exist_ok=True)
        os.makedirs(self.processed_data_path, exist_ok=True)

    def load_data(self) -> Tuple[Any, Any, Any]:
        """Load the dataset from Hugging Face and split into train/val/test.

        Returns:
            Tuple[Any, Any, Any]: Train, validation, and test splits of the dataset.
        """
        dataset_name = self.config["data"]["dataset_name"]
        train_split = self.config["data"]["train_split"]
        val_split = self.config["data"]["validation_split"]
        test_split = self.config["data"]["test_split"]

        # Load the dataset from Hugging Face
        print(f"Loading dataset: {dataset_name}...")
        try:
            dataset = load_dataset(dataset_name)
        except Exception as ex:
            raise ValueError(f"Failed to load dataset '{dataset_name}': {ex}")

        # Split the dataset
        self.dataset = self.split_data(dataset, train_split, val_split, test_split)
        return self.dataset["train"], self.dataset["validation"], self.dataset["test"]

    def split_data(self, dataset: Dataset, train_ratio: float, val_ratio: float, test_ratio: float) -> DatasetDict:
        """Split the dataset into train/val/test subsets.

        Args:
            dataset (Dataset): Original dataset to be split.
            train_ratio (float): Ratio of the dataset for training.
            val_ratio (float): Ratio of the dataset for validation.
            test_ratio (float): Ratio of the dataset for testing.

        Returns:
            DatasetDict: A dictionary containing train, validation, and test splits.
        """
        # Ensure ratios add up to 1
        assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Train/val/test split ratios must sum to 1."

        # Shuffle the dataset
        shuffled = dataset.shuffle(seed=42)

        # Calculate split sizes
        total = len(shuffled)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)

        # Perform the splits
        train_split = shuffled.select(range(train_size))
        val_split = shuffled.select(range(train_size, train_size + val_size))
        test_split = shuffled.select(range(train_size + val_size, total))

        return DatasetDict({"train": train_split, "validation": val_split, "test": test_split})

    def preprocess_data(self) -> Dict[str, Any]:
        """Preprocess the dataset using ChatMusician's tokenizer and instruction format.

        Returns:
            dict: Tokenized train, validation, and test datasets.
        """
        model_name = self.config["data"].get("model_name", "m-a-p/ChatMusician-Base")
        print(f"Loading ChatMusician tokenizer from {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Tokenize train, validation, and test splits
        tokenized_data = {}
        for split_name, split_data in self.dataset.items():
            print(f"Processing {split_name} split...")
            tokenized_data[split_name] = split_data.map(
                self._tokenize_function,
                batched=True,
                remove_columns=split_data.column_names,
                desc=f"Tokenizing {split_name} data"
            )
        return tokenized_data

    def _tokenize_function(self, examples: Dict[str, str]) -> Dict[str, Any]:
        """Tokenize ABC-format examples using ChatMusician's instruction chat format.

        Formats each tune as:
            Human: {instruction} </s> Assistant: {abc_tune} </s>

        Loss is masked (-100) on the prompt portion so the model only learns
        to generate the ABC notation (the Assistant response).

        Args:
            examples (dict): Batch of examples with a "text" field containing ABC tunes.

        Returns:
            dict: Tokenized batch with input_ids, attention_mask, and labels.
        """
        max_seq_len = self.config["data"]["max_sequence_length"]
        instruction = "Using ABC notation, generate a complete musical score."
        prompt_template = f"Human: {instruction} </s> Assistant: "

        # Tokenize the fixed prompt once to get its length
        prompt_ids = self.tokenizer(
            prompt_template,
            add_special_tokens=True,
            return_tensors=None
        )["input_ids"]
        prompt_len = len(prompt_ids)

        full_texts = [
            prompt_template + abc_text + " </s>"
            for abc_text in examples["text"]
        ]

        tokenized = self.tokenizer(
            full_texts,
            padding="max_length",
            truncation=True,
            max_length=max_seq_len,
            return_tensors=None
        )

        # Mask prompt tokens in labels so loss is only on the ABC output
        labels = []
        for input_ids in tokenized["input_ids"]:
            label = [-100] * prompt_len + list(input_ids[prompt_len:])
            label = label[:max_seq_len]
            label += [-100] * (max_seq_len - len(label))
            labels.append(label)

        tokenized["labels"] = labels
        return tokenized

    def export_to_tokenized_format(self, save_dir: str) -> None:
        """Export the tokenized dataset to a serialized disk format.

        Args:
            save_dir (str): Directory to save tokenized datasets and tokenizer.
        """
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # Save tokenized splits into HDF5/Arrow files
        for split_name, tokenized_data in self.dataset.items():
            save_path = os.path.join(save_dir, f"tokenized_{split_name}.arrow")
            print(f"Saving tokenized {split_name} data to {save_path}...")
            tokenized_data.save_to_disk(save_path)

        print("Saving the tokenizer for reuse...")
        self.tokenizer.save_pretrained(save_dir)
