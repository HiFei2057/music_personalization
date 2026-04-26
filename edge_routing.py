"""
edge_routing.py

This module defines the EdgeRouting class, responsible for simulating the edge-server routing logic.
Handles adapter metadata registration, ANN-based retrieval, multi-factor scoring, and efficient routing
of user descriptors to appropriate adapters.
"""

import numpy as np
import faiss
from typing import Dict, List, Any, Tuple
from utils import cosine_similarity, compute_route_score


class EdgeRouting:
    """
    Simulates edge-assisted adapter routing.
    """
    def __init__(self, registry: dict, ann_params: dict):
        """
        Initializes the EdgeRouting object.

        Args:
            registry (dict): Adapter registry containing metadata for centroids, footprints, tags, and resource constraints.
            ann_params (dict): Parameters for Approximate Nearest Neighbor (ANN) index such as index type and search parameters.
        """
        self.registry = registry  # Metadata registry for adapters
        self.ann_index = None  # Faiss ANN index (initialized when adapters are registered)
        self.centroids = []  # List of adapter centroids for ANN index
        self.adapter_ids = []  # List of adapter IDs corresponding to centroids
        self.ann_params = ann_params

    def register_adapter(self, adapter_id: str, metadata: Dict[str, Any]) -> None:
        """
        Registers a new adapter with specified metadata and updates the registry.

        Args:
            adapter_id (str): Unique identifier for the adapter.
            metadata (dict): Metadata containing fields:
                - "centroid" (list or numpy array): Centroid vector for the adapter.
                - "footprint" (list or numpy array): Footprint vector showing behavior shifts.
                - "tags" (list): List of human-readable tags describing the adapter's specialization.
                - "size" (float): Storage size of the adapter in MB.
                - "cost" (float): Marginal inference cost.

        Raises:
            ValueError: If the metadata is incomplete or the adapter_id already exists.
        """
        required_keys = {"centroid", "footprint", "tags", "size", "cost"}
        if not required_keys.issubset(metadata.keys()):
            raise ValueError(f"Missing required metadata fields. Expected keys: {required_keys}")

        if adapter_id in self.registry:
            raise ValueError(f"Adapter ID '{adapter_id}' is already registered.")

        # Validate and normalize metadata
        metadata["centroid"] = np.array(metadata["centroid"]).astype(np.float32)
        metadata["footprint"] = np.array(metadata["footprint"]).astype(np.float32)
        metadata["tags"] = set(metadata["tags"])  # Convert tags to a set for efficient operations.

        self.registry[adapter_id] = metadata
        self.adapter_ids.append(adapter_id)
        self.centroids.append(metadata["centroid"])

        # Refresh the ANN index with updated centroids
        self.build_ann_index()

    def build_ann_index(self) -> None:
        """
        Constructs or updates the Faiss ANN index to support efficient retrieval of adapter centroids.

        This method should be called every time new adapters are registered.
        """
        if not self.centroids:
            raise ValueError("No adapter centroids available for building the ANN index.")

        # Create Faiss index for inner product search (cosine similarity mapping)
        self.ann_index = faiss.IndexFlatIP(len(self.centroids[0]))  # Dimension inferred from the first centroid

        # Add all centroids to the index
        centroid_array = np.stack(self.centroids).astype(np.float32)  # Convert list of centroids to a numpy array
        self.ann_index.add(centroid_array)

    def route_descriptor(self, descriptor: np.ndarray, top_k: int = 3) -> Tuple[str, dict]:
        """
        Routes a user descriptor to the most appropriate adapter.

        Args:
            descriptor (np.ndarray): Low-dimensional user preference vector `z`.
            top_k (int): Number of top adapter candidates to consider.

        Returns:
            Tuple[str, dict]: Selected adapter ID and optional debugging metadata.
        """
        # Normalize descriptor for cosine similarity
        descriptor = descriptor.astype(np.float32) / np.linalg.norm(descriptor)

        # Step 1: Retrieve top-k candidates using ANN index
        if self.ann_index is None or len(self.registry) == 0:
            raise RuntimeError("The ANN index has not been initialized. Register adapters first.")

        distances, indices = self.ann_index.search(np.expand_dims(descriptor, axis=0), top_k)
        candidate_ids = [self.adapter_ids[idx] for idx in indices[0]]  # Map indices back to adapter IDs

        # Step 2: Rerank candidates using scoring function
        best_adapter_id = None
        best_score = float("-inf")
        best_metadata = {}
        config = load_config()  # Load configuration for scoring

        for adapter_id in candidate_ids:
            metadata = self.registry[adapter_id]

            # Check resource constraints
            if metadata["size"] > config["edge_routing"]["resource_constraints"]["max_adapter_size"]:
                continue  # Skip if the adapter exceeds size limit

            if metadata["cost"] > config["edge_routing"]["resource_constraints"]["max_inference_time"]:
                continue  # Skip if the inference cost exceeds the limit

            # Compute the scoring function
            score = compute_route_score(descriptor, metadata, config)

            if score > best_score:
                best_score = score
                best_adapter_id = adapter_id
                best_metadata = metadata  # Retain the metadata for debugging purposes

        # Step 3: Handle fallback case if no eligible candidates found
        if not best_adapter_id:
            return "global_model", {"reason": "No suitable adapter found; defaulting to global model."}

        # Return selected adapter ID and debug metadata
        return best_adapter_id, best_metadata

    def debug_routing_log(self, descriptor: np.ndarray) -> Dict[str, dict]:
        """
        Provide logs for debugging routing behavior.

        Args:
            descriptor (np.ndarray): User descriptor vector.

        Returns:
            Dict[str, dict]: Mapping of adapter IDs to their computed scores and metadata.
        """
        debug_scores = {}
        config = load_config()

        for adapter_id, metadata in self.registry.items():
            score = compute_route_score(descriptor, metadata, config)
            debug_scores[adapter_id] = {
                "score": score,
                "metadata": metadata
            }

        return debug_scores

# Testing EdgeRouting independently
if __name__ == "__main__":
    import random
    from utils import generate_random_descriptor
    
    print("Testing EdgeRouting module...")

    # Sample adapter metadata registry
    sample_registry = {
        "adapter_1": {
            "centroid": [0.1, 0.2, 0.3],
            "footprint": [0.05, 0.10, 0.15],
            "tags": ["key-C", "meter-3/4"],
            "size": 4.5,
            "cost": 10.5
        },
        "adapter_2": {
            "centroid": [0.3, 0.6, 0.2],
            "footprint": [0.2, 0.1, 0.1],
            "tags": ["key-G", "meter-4/4"],
            "size": 6.0,
            "cost": 12.0
        },
    }

    ann_params = {
        "index_type": "Flat",
        "cluster_probes": 10
    }

    edge_router = EdgeRouting(registry=sample_registry, ann_params=ann_params)
    edge_router.register_adapter("adapter_1", sample_registry["adapter_1"])
    edge_router.register_adapter("adapter_2", sample_registry["adapter_2"])

    # Generate random descriptor
    config = load_config()
    random_descriptor = generate_random_descriptor(config)

    # Perform routing
    selected_adapter, metadata = edge_router.route_descriptor(random_descriptor, top_k=1)
    print(f"Selected Adapter ID: {selected_adapter}")
    print(f"Selected Metadata: {metadata}")

    # Debugging
    debug_log = edge_router.debug_routing_log(random_descriptor)
    for adapter_id, info in debug_log.items():
        print(f"Debug Log - Adapter {adapter_id}: {info}")
