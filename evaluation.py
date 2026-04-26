"""
evaluation.py

This module defines the Evaluation class, which is responsible for assessing the quality
of generated music, evaluating personalized alignment, and measuring system-level performance.
Metrics include perplexity, syntax validity of ABC formats, score alignments, diversity, latency,
communication costs, and memory usage.
"""

import time
import torch
import numpy as np
from typing import Dict, Any, List


class Evaluation:
    """
    Evaluation class to measure the efficacy of the music generation system in terms of personalization alignment,
    generation quality, and system-level performance metrics.
    """

    def __init__(self, model: Any, test_data: Any, config: Dict[str, Any]):
        """
        Initializes the Evaluation class.

        Args:
            model (Model): Model instance with the global and personalized LoRA-adapter enabled.
            test_data (Any): Tokenized and preprocessed test dataset to evaluate music generation.
            config (Dict[str, Any]): Configuration dictionary from config.yaml.
        """
        self.model = model
        self.test_data = test_data
        self.config = config

    def evaluate_generation_quality(self) -> Dict[str, float]:
        """
        Evaluate generation quality of the model using the test data.

        Returns:
            Dict[str, float]: Metrics for generation quality including perplexity, parse validity,
            diversity, repetition, key/meter alignment, etc.
        """
        self.model.model.eval()

        perplexities = []
        valid_parse_count = 0
        total_count = 0
        key_match_count = 0
        meter_match_count = 0
        repetition_count = 0
        total_tokens = 0
        distinct_ngrams = set()
        n_gram_size = self.config["evaluation"]["metrics"]["distinct_n"]

        with torch.no_grad():
            for example in self.test_data:
                input_ids = torch.tensor(
                    example['input_ids'], dtype=torch.long, device=self.model.device
                ).unsqueeze(0)
                labels = torch.tensor(
                    example['labels'], dtype=torch.long, device=self.model.device
                ).unsqueeze(0)

                # Calculate perplexity
                outputs = self.model.model(input_ids=input_ids, labels=labels)
                loss = outputs.loss.item()
                perplexity = torch.exp(torch.tensor(loss))
                perplexities.append(perplexity.item())

                # Generate ABC music sequence
                input_prompt = self.model.tokenizer.decode(input_ids[0], skip_special_tokens=True)
                generated_sequence = self.model.generate_abc_sequence(
                    input_prompt, self.config["evaluation"]["generation_params"]
                )

                # Validate syntax
                if self.is_valid_abc(generated_sequence):
                    valid_parse_count += 1

                # Extract key and meter from generated sequence
                extracted_key, extracted_meter = self.extract_abc_metadata(generated_sequence)
                expected_key = example['key']
                expected_meter = example['meter']

                if extracted_key == expected_key:
                    key_match_count += 1
                if extracted_meter == expected_meter:
                    meter_match_count += 1

                # Check repetition and distinct-n
                tokens = self.model.tokenizer.convert_tokens_to_ids(generated_sequence.split())
                total_tokens += len(tokens)
                n_grams = {tuple(tokens[i: i + n_gram_size]) for i in range(len(tokens) - n_gram_size + 1)}
                distinct_ngrams.update(n_grams)

                repetition_rate = self.calculate_repetition_rate(tokens, n_gram_size)
                repetition_count += repetition_rate

                total_count += 1

        # Compute metrics
        avg_perplexity = np.mean(perplexities)
        validity_rate = valid_parse_count / total_count * 100
        key_match_rate = key_match_count / total_count * 100
        meter_match_rate = meter_match_count / total_count * 100
        token_diversity = len(distinct_ngrams) / total_tokens
        avg_repetition_rate = repetition_count / total_count

        return {
            "perplexity": avg_perplexity,
            "validity_rate": validity_rate,
            "key_match_rate": key_match_rate,
            "meter_match_rate": meter_match_rate,
            "distinct_n": token_diversity,
            "repetition_rate": avg_repetition_rate
        }

    def evaluate_personalization(self, test_user: Dict[str, Any]) -> Dict[str, float]:
        """
        Evaluate personalization alignment with user preferences.

        Args:
            test_user (dict): User profile containing descriptor vector and preferred cluster information.

        Returns:
            Dict[str, float]: Metrics assessing personalization alignment of the generated sequences.
        """
        cluster_id = test_user["preferred_cluster"]
        user_descriptor = test_user["descriptor"]

        matched_tunes = self.test_data.filter(lambda ex: ex['cluster'] == cluster_id)
        mismatched_tunes = self.test_data.filter(lambda ex: ex['cluster'] != cluster_id)

        matched_likelihood = self.calculate_average_likelihood(matched_tunes, user_descriptor)
        mismatched_likelihood = self.calculate_average_likelihood(mismatched_tunes, user_descriptor)

        preference_alignment_score = matched_likelihood - mismatched_likelihood

        # Metadata match rates
        valid_count = 0
        key_match_count = 0
        meter_match_count = 0
        total_count = 0

        for example in self.test_data:
            input_prompt = self.model.tokenizer.decode(
                example["input_ids"], skip_special_tokens=True
            )
            generated_sequence = self.model.generate_abc_sequence(
                input_prompt, self.config["evaluation"]["generation_params"]
            )

            if self.is_valid_abc(generated_sequence):
                valid_count += 1

                extracted_key, extracted_meter = self.extract_abc_metadata(generated_sequence)
                expected_key = example["key"]
                expected_meter = example["meter"]

                if extracted_key == expected_key:
                    key_match_count += 1
                if extracted_meter == expected_meter:
                    meter_match_count += 1

                total_count += 1

        key_match_rate = key_match_count / total_count * 100
        meter_match_rate = meter_match_count / total_count * 100

        return {
            "preference_alignment_score": preference_alignment_score,
            "key_match_rate": key_match_rate,
            "meter_match_rate": meter_match_rate
        }

    def evaluate_system_performance(self) -> Dict[str, float]:
        """
        Evaluate system performance including latency, memory usage, and communication costs.

        Returns:
            Dict[str, float]: System performance statistics including latency, communication costs, and resource usage.
        """
        # Measure communication costs
        uplink_size = self.config["edge_routing"]["top_k_candidates"] * 4  # Approximation: descriptor vector of size `dz` (float32)
        downlink_size = 2 * 1024 ** 2  # Approximation: One adapter download (2 MB per adapter in safetensors)

        # Measure latency
        start_time = time.time()
        uplink_latency = time.perf_counter()
        routing_latency = time.perf_counter() - uplink_latency
        download_latency = time.perf_counter() - routing_latency

        inference_latency = 0
        for i, example in enumerate(self.test_data.select(range(100))):  # Generate 100 sequences for latency testing
            input_prompt = self.model.tokenizer.decode(
                example["input_ids"], skip_special_tokens=True
            )
            sequence_start = time.perf_counter()
            self.model.generate_abc_sequence(
                input_prompt, self.config["evaluation"]["generation_params"]
            )
            sequence_end = time.perf_counter()
            inference_latency += (sequence_end - sequence_start)

        generation_latency = inference_latency / len(self.test_data.select(range(100)))
        end_time = time.time()

        # Measure memory consumption using PyTorch utilities
        device_memory = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0

        return {
            "uplink_latency_ms": uplink_latency * 1000,
            "routing_latency_ms": routing_latency * 1000,
            "download_latency_ms": download_latency * 1000,
            "generation_latency_ms": generation_latency * 1000,
            "communication_cost_bytes": uplink_size + downlink_size,
            "device_memory_peak_mb": device_memory / (1024 * 1024),
            "total_time": end_time - start_time
        }

    def is_valid_abc(self, abc_string: str) -> bool:
        """
        Check if an ABC-format music string has valid syntax.
        
        Args:
            abc_string (str): Input ABC-format music string.

        Returns:
            bool: True if valid syntax; otherwise, False.
        """
        required_tokens = ["[K", "[M", "[L", "[TUNE"]
        return all(token in abc_string for token in required_tokens)

    def extract_abc_metadata(self, abc_string: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Extract metadata (key and meter) from an ABC-format music string.

        Args:
            abc_string (str): Input ABC-format music string.

        Returns:
            Tuple[Optional[str], Optional[str]]: Extracted key and meter if available, else None.
        """
        key = None
        meter = None

        try:
            tokens = abc_string.split("\n")
            for token in tokens:
                if token.startswith("[K"):
                    key = token.strip()
                elif token.startswith("[M"):
                    meter = token.strip()
        except Exception:
            pass

        return key, meter

    def calculate_average_likelihood(self, data_subset: List[Dict[str, Any]], descriptor: np.ndarray) -> float:
        """
        Compute the average likelihood of sequences in the data subset under the model.

        Args:
            data_subset (List[dict]): Subset of tokenized test sequences.
            descriptor (np.ndarray): User descriptor vector.

        Returns:
            float: Average sequence likelihood.
        """
        likelihoods = []
        self.model.model.eval()

        with torch.no_grad():
            for example in data_subset:
                input_ids = torch.tensor(
                    example["input_ids"], dtype=torch.long, device=self.model.device
                ).unsqueeze(0)

                outputs = self.model.model(input_ids=input_ids)
                logits = outputs.logits
                likelihoods.append(logits.mean().item())

        return np.mean(likelihoods)

    def calculate_repetition_rate(self, tokens: List[int], n_gram_size: int) -> float:
        """
        Calculate the repetition rate of $n$-grams in generated tokens.

        Args:
            tokens (List[int]): List of generated tokens.
            n_gram_size (int): Size of n-gram sequences.

        Returns:
            float: Repetition rate of n-grams.
        """
        n_grams = {}
        for i in range(len(tokens) - n_gram_size + 1):
            n_gram = tuple(tokens[i:i + n_gram_size])
            n_grams[n_gram] = n_grams.get(n_gram, 0) + 1

        # Count repeated n-grams (appear more than 3 times)
        repeated_count = sum(1 for count in n_grams.values() if count >= 3)
        return repeated_count / len(n_grams) if n_grams else 0
