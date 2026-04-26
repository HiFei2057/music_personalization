"""
dataset_loader.py

This module implements the DatasetLoader class, which is responsible for downloading,
loading, preprocessing, tokenizing, and splitting the ABC music dataset (`tglcourse/abc_tunes`).
"""

import os
import numpy as np
from typing import Tuple, Dict, Any
from datasets import load_dataset, DatasetDict
from transformers import PreTrainedTokenizerFast
from tokenizers import ByteLevelBPETokenizer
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
        """Preprocess the dataset by cleaning, formatting, and tokenizing.

        Returns:
            dict: Tokenized train, validation, and test datasets.
        """
        # Initialize tokenizer
        tokenizer_path = os.path.join(self.tokenizer_path, "tokenizer.json")
        if os.path.exists(tokenizer_path):
            print("Loading existing tokenizer...")
            self.tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        else:
            print("Training a new tokenizer...")
            self.tokenizer = self._train_tokenizer()
            self.tokenizer.save_pretrained(self.tokenizer_path)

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

    def _train_tokenizer(self) -> PreTrainedTokenizerFast:
        """Train a Byte-Level BPE tokenizer for the ABC dataset.

        Returns:
            PreTrainedTokenizerFast: Trained tokenizer object.
        """
        vocab_size = self.config["model"]["vocab_size"]
        max_sequence_length = self.config["model"]["max_sequence_length"]

        special_tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        tokenizer = ByteLevelBPETokenizer()
        tokenizer.train(files=self.dataset["train"]["text"], vocab_size=vocab_size, special_tokens=special_tokens)

        # Wrap with Hugging Face tokenizer API
        return PreTrainedTokenizerFast(tokenizer=tokenizer, truncation=True, max_length=max_sequence_length)

    def _tokenize_function(self, examples: Dict[str, str]) -> Dict[str, Any]:
        """Apply tokenization to an ABC-format example.

        Args:
            examples (dict): Example containing a sequence for tokenization.

        Returns:
            dict: Tokenized version of the example.
        """
        max_sequence_length = self.config["data"]["max_sequence_length"]
        tokenized_output = self.tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_sequence_length
        )
        return tokenized_output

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
