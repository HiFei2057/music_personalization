"""
model.py

Provides the Model class to implement a decoder-only autoregressive transformer
and manage LoRA adapter integration for lightweight personalization.
"""

import os
import torch
import torch.nn as nn
from transformers import BertConfig, BertForSequenceClassification, AutoModelForCausalLM
from typing import Dict, Union, Optional, Any


class Model:
    def __init__(self, config: Dict[str, Any]):
        """Initialize the Model class with configuration parameters.

        Args:
            config (Dict[str, Any]): Configuration dictionary.
        """
        self.config = config
        self.model = None
        self.lora_adapters = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = config["data"].get("base_model_path", "./model_checkpoints")

    def load_base_model(self) -> nn.Module:
        """Initialize and load the base autoregressive transformer model.

        Returns:
            nn.Module: Transformer model with the parameters specified in the configuration.
        """
        model_config = BertConfig.from_pretrained(
            "bert-base-uncased",
            vocab_size=self.config["model"]["vocab_size"],
            hidden_size=self.config["model"]["hidden_size"],
            num_hidden_layers=self.config["model"]["num_layers"],
            num_attention_heads=self.config["model"]["num_heads"],
            max_position_embeddings=self.config["model"]["max_sequence_length"]
        )
        self.model = AutoModelForCausalLM.from_config(model_config).to(self.device)

        # If a pre-trained base model exists, load its weights
        if os.path.exists(self.model_path):
            print(f"Loading base model weights from: {self.model_path}")
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        else:
            print("No pre-trained weights found; initializing base model with random weights.")

        return self.model

    def add_lora_adapter(self, adapter_params: Dict[str, Any]) -> None:
        """Add LoRA adapters to the Transformer model.

        Args:
            adapter_params (Dict[str, Any]): Parameters for LoRA adapters including rank and scaling factor.
        """
        import lora_adapter  # Importing external LoRAAdapter for integration.

        target_modules = adapter_params.get("target_modules", ["Wq", "Wv"])
        rank = adapter_params.get("rank", self.config["model"]["adapter"]["rank"])
        alpha = adapter_params.get("alpha", self.config["model"]["adapter"]["alpha"])
        activation = adapter_params.get("activation", self.config["model"]["adapter"].get("activation", "gelu"))

        for name, module in self.model.named_modules():
            if any(target_module in name for target_module in target_modules):
                lora = lora_adapter.LoRAAdapter(
                    module.weight.size(-1), rank, alpha, activation
                )
                self.lora_adapters[name] = lora
                module.add_module("lora", lora)
                print(f"Added LoRA adapter to {name}.")

    def save_adapter(self, save_path: str) -> None:
        """Save the active LoRA adapters to a file.

        Args:
            save_path (str): Filepath to save adapter-specific weights.
        """
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        adapter_state_dict = {name: lora.state_dict() for name, lora in self.lora_adapters.items()}
        torch.save(adapter_state_dict, save_path)
        print(f"LoRA adapter weights saved to {save_path}")

    def load_adapter(self, adapter_path: str) -> None:
        """Load LoRA adapter weights from the file and attach them to the model.

        Args:
            adapter_path (str): Path to the adapter checkpoint file.
        """
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"No adapter checkpoint file found at {adapter_path}.")

        adapter_state_dict = torch.load(adapter_path, map_location=self.device)

        for name, weights in adapter_state_dict.items():
            if name in self.lora_adapters:
                self.lora_adapters[name].load_state_dict(weights)
                print(f"Loaded LoRA adapter weights for {name}.")
            else:
                raise ValueError(f"Adapter layer '{name}' not found in the current model!")

    def generate_abc_sequence(
        self, input_prompt: str, params: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate ABC music sequence based on the provided prompt.

        Args:
            input_prompt (str): Input ABC notation prompt string.
            params (Dict[str, Any], optional): Dictionary for generation params, such as max length.

        Returns:
            str: Generated ABC notation sequence.
        """
        if self.model is None:
            raise RuntimeError("Base model is not initialized. Please load the model using 'load_base_model()'.")

        # Default generation parameters
        gen_params = {
            "max_length": self.config["model"]["max_sequence_length"],
            "temperature": params.get("temperature", 1.0),
            "top_k": params.get("top_k", 50),
            "top_p": params.get("top_p", 0.95),
            "do_sample": params.get("do_sample", True),
            "pad_token_id": self.tokenizer.eos_token_id
        }

        # Tokenize input prompt
        input_ids = self.tokenizer.encode(input_prompt, return_tensors="pt").to(self.device)

        # Generate sequence
        with torch.no_grad():
            output = self.model.generate(input_ids, **gen_params)

        # Decode tokens into ABC string
        decoded_sequence = self.tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"Generated ABC sequence:\n{decoded_sequence}")

        return decoded_sequence
