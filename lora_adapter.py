"""
lora_adapter.py

This module defines the LoRAAdapter class responsible for implementing
Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning of transformer models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LoRAAdapter(nn.Module):
    """
    Implements the LoRA adapter for low-rank adaptation of specific attention matrices
    in a transformer model.
    """

    def __init__(self, input_dim: int, rank: int, alpha: int, activation: str = "gelu"):
        """
        Initializes the LoRAAdapter.

        Args:
            input_dim (int): Size of the input tensor (hidden dimension of transformer).
            rank (int): Rank of the low-rank adaptation (controls dimensionality reduction).
            alpha (int): Scaling factor for low-rank updates.
            activation (str, optional): Name of activation function to use. Defaults to "gelu".
        """
        super(LoRAAdapter, self).__init__()

        # Validate inputs
        assert input_dim > 0, "Input dimension must be positive."
        assert rank > 0, "Rank must be a positive integer."
        assert alpha > 0, "Alpha must be a positive scaling factor."
        assert activation in ["gelu", "relu", "none"], (
            f"Unsupported activation: {activation}. Supported: 'gelu', 'relu', 'none'."
        )

        # Store configuration
        self.input_dim = input_dim
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # Normalized scaling factor
        self.activation = activation

        # Define the LoRA weights
        self.weight_down = nn.Parameter(torch.empty(input_dim, rank))  # A: Down-projection
        self.weight_up = nn.Parameter(torch.empty(rank, input_dim))  # B: Up-projection

        # Initialize weights
        self.initialize_weights()

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the LoRA adapter.

        Args:
            input_tensor (torch.Tensor): Input tensor of shape [batch_size, seq_length, input_dim].

        Returns:
            torch.Tensor: Tensor modified by the LoRA adapter, of the same shape as input.
        """
        # Perform down-projection (input_dim -> rank)
        down_projected = torch.matmul(input_tensor, self.weight_down)

        # Apply activation if specified
        if self.activation == "gelu":
            down_projected = F.gelu(down_projected)
        elif self.activation == "relu":
            down_projected = F.relu(down_projected)

        # Perform up-projection (rank -> input_dim) and scale
        up_projected = torch.matmul(down_projected, self.weight_up)
        output_tensor = up_projected * self.scaling

        return output_tensor

    def initialize_weights(self):
        """
        Initializes the weights of the LoRA adapter.
        """
        nn.init.xavier_normal_(self.weight_down)  # Xavier initialization for down-projection
        nn.init.zeros_(self.weight_up)  # Zero initialization for up-projection (stable start)

    def save_adapter(self, save_path: str) -> None:
        """
        Saves the adapter weights and configuration metadata to a file.

        Args:
            save_path (str): Path to save the adapter parameters and configuration.
        """
        # Create a dictionary for saving
        save_data = {
            "weight_down": self.weight_down.detach().cpu(),
            "weight_up": self.weight_up.detach().cpu(),
            "input_dim": self.input_dim,
            "rank": self.rank,
            "alpha": self.alpha,
            "activation": self.activation,
        }

        # Save to specified path
        torch.save(save_data, save_path)
        print(f"LoRA adapter saved to {save_path}.")

    def load_adapter(self, adapter_path: str) -> None:
        """
        Loads the adapter weights and configuration from a file.

        Args:
            adapter_path (str): Path of the adapter checkpoint file.
        """
        if not adapter_path:
            raise ValueError("Invalid adapter path provided.")
        if not torch.cuda.is_available():
            raise RuntimeError("Pretrained adapter models require GPU compatibility.")

        # Load the saved state
        checkpoint = torch.load(adapter_path)

        # Validate dimensions
        if (
            checkpoint["input_dim"] != self.input_dim
            or checkpoint["rank"] != self.rank
            or checkpoint["alpha"] != self.alpha
        ):
            raise ValueError(
                f"Adapter mismatch with current configuration. Expected Input Dim: {self.input_dim}, "
                f"Rank: {self.rank}, and Alpha: {self.alpha}. Found: Input Dim: {checkpoint['input_dim']}, "
                f"Rank: {checkpoint['rank']}, Alpha: {checkpoint['alpha']}."
            )

        # Load weights and metadata
        self.weight_down.data.copy_(checkpoint["weight_down"])
        self.weight_up.data.copy_(checkpoint["weight_up"])
        print(f"LoRA adapter weights loaded from {adapter_path}.")

# Ensure the __name__ directive for direct module testing
if __name__ == "__main__":
    print("Testing LoRAAdapter...")

    input_dim = 768
    rank = 16
    alpha = 32
    activation = "gelu"

    # Initialize the adapter
    lora = LoRAAdapter(input_dim=input_dim, rank=rank, alpha=alpha, activation=activation)
    print(f"LoRA Adapter initialized:\n{lora}")

    # Test it with a random tensor
    test_input = torch.randn(4, 128, input_dim)  # [batch_size=4, seq_length=128, input_dim=768]
    print(f"Input Tensor Shape: {test_input.shape}")

    # Forward pass
    output = lora(test_input)
    print(f"Output Tensor Shape: {output.shape}")

    # Test save and load
    test_save_path = "test_lora_adapter.pth"
    lora.save_adapter(test_save_path)
    lora.load_adapter(test_save_path)
