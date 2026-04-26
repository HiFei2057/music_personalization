"""
main.py

Entry point for orchestrating the entire pipeline, including configuration loading, dataset preparation,
model initialization, training (base model and LoRA adapters), edge routing simulation, and evaluation.
"""

import os
import json
from typing import Dict, Any

from utils import load_config, generate_random_descriptor
from dataset_loader import DatasetLoader
from model import Model
from trainer import Trainer
from edge_routing import EdgeRouting
from evaluation import Evaluation

def main(config_path: str = "config.yaml") -> None:
    """
    Main entry point for executing the music generation pipeline.

    Args:
        config_path (str): Path to the configuration file (default: "config.yaml").

    Returns:
        None
    """
    # 1. Load Configuration
    config = load_config(config_path)
    print("Configuration loaded successfully.")

    # 2. Dataset Preparation
    print("Starting dataset preparation...")
    dataset_loader = DatasetLoader(config=config)
    train_data, val_data, test_data = dataset_loader.load_data()
    processed_data = dataset_loader.preprocess_data()
    print("Dataset preparation completed.")

    # 3. Model Initialization
    model = Model(config=config)
    model.load_base_model()
    print("Base model initialized.")

    # 4. Training Workflow
    print("Starting model training...")
    trainer = Trainer(model=model, data=processed_data, config=config)
    trainer.train()

    print("Base model training completed. Training LoRA adapters...")
    num_clusters = config["evaluation"]["simulated_users"]["num_clusters"]
    for cluster_idx in range(num_clusters):
        print(f"Fine-tuning LoRA adapter for cluster {cluster_idx}...")
        trainer.train_lora_adapters(num_clusters=num_clusters)
    print("LoRA adapter fine-tuning completed.")

    # 5. Edge Routing Setup
    print("Setting up edge routing...")
    edge_router = EdgeRouting(
        registry={},
        ann_params=config["edge_routing"]["ann_params"]
    )

    # Register adapters in the routing registry
    for cluster_idx in range(num_clusters):
        adapter_path = os.path.join(model.model_path, f"adapter_cluster_{cluster_idx}.pth")
        adapter_metadata = {
            "centroid": generate_random_descriptor(config),
            "footprint": generate_random_descriptor(config),
            "tags": ["key-C", "meter-3/4"],  # Example tags; replace with real metadata extraction
            "size": 4.5,  # Example size; replace with actual size computation
            "cost": 10.5  # Example cost; replace with benchmarking values
        }
        edge_router.register_adapter(adapter_id=f"cluster_{cluster_idx}", metadata=adapter_metadata)
    print("Edge routing setup complete.")

    # 6. Simulated Device Sessions
    print("Simulating device interactions...")
    session_results = []
    for user_idx in range(10):  # Simulate 10 user sessions
        print(f"Simulating session for user {user_idx}...")
        user_descriptor = generate_random_descriptor(config)

        # Route to best adapter and obtain adapter ID
        adapter_id, metadata = edge_router.route_descriptor(descriptor=user_descriptor, top_k=config["edge_routing"]["top_k_candidates"])

        if adapter_id == "global_model":
            print(f"User {user_idx}: Fallback to global model due to no matching adapter.")
        else:
            print(f"User {user_idx}: Routed to adapter {adapter_id}.")

        # Load assigned adapter into the model
        adapter_path = os.path.join(model.model_path, f"{adapter_id}.pth")
        model.load_adapter(adapter_path=adapter_path)

        # Generate music for the user
        simulated_user_data = {
            "keys": [random.choice(range(12)) for _ in range(100)],
            "meters": [random.choice(range(8)) for _ in range(100)],
            "rhythmic_bigrams": list(np.random.randint(0, 10, 16))
        }
        user_descriptor = generate_random_descriptor(simulated_user_data, config)
        input_prompt = "<BEGIN>"
        
        generated_music = model.generate_abc_sequence(
