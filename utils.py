"""
utils.py

Contains utility functions for centralized configuration management, descriptor generation,
similarity computation, scoring, and metadata handling.
"""

import os
import yaml
import numpy as np
from scipy.spatial.distance import cosine
from typing import Dict, Any


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load and validate the project configuration from a YAML file.

    Args:
        config_path (str): Path to the config.yaml file.

    Returns:
        Dict[str, Any]: Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file is not found.
        ValueError: If the configuration file is malformed.
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found at path: {config_path}")
    except yaml.YAMLError as err:
        raise ValueError(f"Error while parsing the YAML configuration file: {err}")


def generate_descriptor(user_data: dict, config: dict) -> np.ndarray:
    """Generate a compact descriptor vector based on user history and local statistics.

    Args:
        user_data (dict): User listening history in ABC-format or tokenized representation.
        config (dict): Configuration dictionary to specify descriptor parameters.

    Returns:
        np.ndarray: Compact descriptor vector `z`.
    """
    max_sequence_length = config["data"]["max_sequence_length"]

    # Generate key histogram (12 buckets)
    keys = user_data.get("keys", [])
    key_histogram = np.zeros(12)
    for key in keys:
        key_histogram[key] += 1
    key_histogram /= key_histogram.sum()  # Normalize histogram

    # Generate meter histogram (8 buckets)
    meters = user_data.get("meters", [])
    meter_histogram = np.zeros(8)
    for meter in meters:
        meter_histogram[meter] += 1
    meter_histogram /= meter_histogram.sum()  # Normalize histogram

    # Generate rhythmic bigram counts (arbitrary example, 16 dimensions)
    rhythmic_bigrams = user_data.get("rhythmic_bigrams", np.zeros(16))
    rhythmic_bigrams /= rhythmic_bigrams.sum()  # Normalize counts

    # Concatenate all features
    combined_features = np.concatenate((key_histogram, meter_histogram, rhythmic_bigrams))

    # Dimensionality reduction (PCA or random projection) to target dimension `d_z`
    target_dim = config["model"]["max_sequence_length"]
    descriptor = combined_features[:target_dim]  # Simple truncation for demo purposes

    return descriptor


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a (np.ndarray): Input vector A.
        vec_b (np.ndarray): Input vector B.

    Returns:
        float: Cosine similarity value between `vec_a` and `vec_b`.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:  # Handle zero vectors
        return 0.0
    return 1 - cosine(vec_a, vec_b)


def compute_route_score(
    descriptor: np.ndarray,
    metadata: Dict[str, Any],
    config: Dict[str, Any]
) -> float:
    """Compute the score of an adapter against the user descriptor for edge routing.

    Args:
        descriptor (np.ndarray): Compact descriptor vector (user profile).
        metadata (dict): Adapter metadata including centroids, footprints, and tags.
        config (dict): Configuration containing scoring weights.

    Returns:
        float: Adapter routing score `S_j`.
    """
    weights = config["edge_routing"]["sim_weights"]
    constraints = config["edge_routing"]["resource_constraints"]

    # Extract metadata fields
    centroid = np.array(metadata["centroid"])
    footprint = np.array(metadata["footprint"])
    tags = set(metadata["tags"])
    adapter_size = metadata["size"]
    inference_cost = metadata["cost"]

    # Compute score components
    preference_similarity = cosine_similarity(descriptor, centroid)
    footprint_similarity = cosine_similarity(descriptor, footprint)  # Assuming W is identity or predefined
    tag_similarity = len(set(descriptor.keys()) & tags) / len(tags)  # Naive tag overlap %

    # Resource penalty
    resource_penalty = (
        adapter_size / constraints["max_adapter_size"]
        + inference_cost / constraints["max_inference_time"]
    )

    # Final score computation
    score = (
        weights["preference_similarity"] * preference_similarity
        + weights["footprint_similarity"] * footprint_similarity
        + weights["tag_similarity"] * tag_similarity
        - resource_penalty
    )
    return score


def register_adapter(
    adapter_registry: Dict[str, Dict],
    adapter_id: str,
    metadata: Dict[str, Any]
) -> None:
    """Register adapter metadata into the edge registry.

    Args:
        adapter_registry (dict): Registry containing adapter metadata.
        adapter_id (str): Identifier for the adapter being registered.
        metadata (dict): Metadata associated with this adapter (e.g., centroid, footprint, tags, size, cost).

    Returns:
        None
    """
    if adapter_id in adapter_registry:
        raise ValueError(f"Adapter ID '{adapter_id}' already exists in registry.")

    # Validate metadata (example checks, can be expanded)
    if "centroid" not in metadata or "footprint" not in metadata or "tags" not in metadata:
        raise ValueError(f"Metadata for adapter ID '{adapter_id}' is incomplete.")

    adapter_registry[adapter_id] = metadata


def generate_random_descriptor(config: dict) -> np.ndarray:
    """Generate a synthetic random descriptor vector for baseline or simulated evaluation.

    Args:
        config (dict): Global configuration.

    Returns:
        np.ndarray: Random descriptor vector `z`.
    """
    preference_drift = config["evaluation"]["simulated_users"]["preference_drift"]
    target_dim = config["model"]["max_sequence_length"]

    # Generate random values affected by preference drift
    random_seed = np.random.uniform(0, preference_drift, target_dim)
    descriptor = np.random.random(target_dim) * (1 + random_seed)

    # Normalize and return
    descriptor /= np.linalg.norm(descriptor) if np.linalg.norm(descriptor) > 0 else 1
    return descriptor
