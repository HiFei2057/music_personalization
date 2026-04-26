"""
model.py

Provides the Model class to load ChatMusician (LLaMA2-based) as the base model
and manage PEFT LoRA adapter integration for lightweight personalization.
"""

import os
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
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
        """Load ChatMusician (LLaMA2-based) as the base model with its tokenizer.

        Returns:
            nn.Module: ChatMusician causal LM model ready for inference/fine-tuning.
        """
        model_name = self.config["data"].get("model_name", "m-a-p/ChatMusician-Base")

        print(f"Loading ChatMusician tokenizer from {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Loading ChatMusician model from {model_name}...")
        load_kwargs = {
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            load_kwargs["torch_dtype"] = torch.float16
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

        if not torch.cuda.is_available():
            self.model = self.model.to(self.device)

        print("ChatMusician model loaded successfully.")
        return self.model

    def add_lora_adapter(self, adapter_params: Dict[str, Any]) -> None:
        """Wrap the model with PEFT LoRA adapters for parameter-efficient fine-tuning.

        Args:
            adapter_params (Dict[str, Any]): Parameters for LoRA adapters including rank and scaling factor.
        """
        target_modules = adapter_params.get(
            "target_modules",
            self.config["model"]["adapter"].get("target_modules", ["q_proj", "v_proj"])
        )
        rank = adapter_params.get("rank", self.config["model"]["adapter"]["rank"])
        alpha = adapter_params.get("alpha", self.config["model"]["adapter"]["alpha"])

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
            inference_mode=False
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        print("PEFT LoRA adapter added to ChatMusician model.")

    def save_adapter(self, save_path: str) -> None:
        """Save the PEFT LoRA adapter weights to a directory.

        Args:
            save_path (str): Directory path to save the PEFT adapter.
        """
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        print(f"LoRA adapter saved to {save_path}")

    def load_adapter(self, adapter_path: str) -> None:
        """Load a PEFT LoRA adapter and attach it to the base model.

        Args:
            adapter_path (str): Directory path to the saved PEFT adapter.
        """
        if not os.path.exists(adapter_path):
            raise FileNotFoundError(f"No adapter checkpoint found at {adapter_path}.")
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        print(f"LoRA adapter loaded from {adapter_path}.")

    def generate_abc_sequence(
        self, input_prompt: str, params: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate ABC music sequence using ChatMusician's chat format.

        Args:
            input_prompt (str): Music generation instruction or ABC notation prompt string.
            params (Dict[str, Any], optional): Dictionary for generation params.

        Returns:
            str: Generated ABC notation sequence.
        """
        if self.model is None:
            raise RuntimeError("Base model is not initialized. Please load the model using 'load_base_model()'.")
        if params is None:
            params = {}

        # Format using ChatMusician's instruction chat template
        chat_prompt = f"Human: {input_prompt} </s> Assistant: "

        gen_params = {
            "max_new_tokens": params.get("max_new_tokens", 512),
            "temperature": params.get("temperature", 1.0),
            "top_k": params.get("top_k", 50),
            "top_p": params.get("top_p", 0.95),
            "do_sample": params.get("do_sample", True),
            "pad_token_id": self.tokenizer.eos_token_id,
            "repetition_penalty": params.get("repetition_penalty", 1.1)
        }

        input_ids = self.tokenizer(chat_prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            output = self.model.generate(input_ids, **gen_params)

        # Decode only the newly generated tokens (after the prompt)
        generated_ids = output[0][input_ids.shape[1]:]
        decoded_sequence = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        print(f"Generated ABC sequence:\n{decoded_sequence}")

        return decoded_sequence
