"""
Evaluation API for Data-to-Data Rectified Flow on FashionMNIST

This module provides a comprehensive framework for evaluating semantic meaningfulness
of interpolation trajectories. It implements:

1. Baseline trajectory generators:
   - Identity: no transport (x_t = x_0)
   - Global Shift: class-level mean transport
   - Linear Pixel: direct pixel interpolation (oracle-style)
   - NN-matched Linear: linear interpolation to nearest neighbor (oracle-style)

2. Classifier-based semantic criteria:
   - Classifier-confidence proxy (not a data-distribution plausibility score)
   - Semantic Progression: how consistently semantic properties change
   - Target Alignment & Consistency: movement toward target
   - Source-class confidence change
   - Smoothness: local continuity along trajectory

3. Quantitative metrics computed along trajectories as functions of time t

4. Comparative analysis between RF and baseline methods

All evaluation functions are batched and GPU-accelerated. Metrics are computed
as curves (over trajectory steps) rather than single aggregate values, enabling
detailed path-quality analysis
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from api.flow_model_api import build_transform


# CLASSIFIER FOR SEMANTIC EVALUATION

class FashionMNISTEvalClassifier(nn.Module):
    """
    Lightweight semantic classifier trained on FashionMNIST.
    
    Used as a semantic proxy to measure:
    - target-class confidence (for target alignment)
    - class-wise probabilities (for semantic progression)
    - trajectory diversity (entropy along path)
    
    Architecture: simple CNN, trained independently on the FashionMNIST training
    split. This keeps evaluation orthogonal to flow model being evaluated.
    `width` sets the channels of the three conv layers (width, 2*width, 4*width).
    The last feature map is average-pooled to `pool` x `pool` positions, so the
    penultimate feature vector has 4*width*pool*pool dimensions. `pool=1` (global
    average pooling) discards the spatial layout; `pool=2` keeps a coarse one.
    """
    
    def __init__(self, image_size: int = 32, channels: int = 1, width: int = 16, pool: int = 1):
        super().__init__()
        if width < 1 or pool < 1:
            raise ValueError("width and pool must be at least 1")
        self.image_size = image_size
        self.channels = channels
        self.width = width
        self.pool = pool
        
        # small CNN: 3 conv layers + 2 FC layers
        self.features = nn.Sequential(
            nn.Conv2d(channels, width, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(2 * width, 4 * width, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((pool, pool)),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4 * width * pool * pool, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: x -> [batch, 10] logits.
        """
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the flattened penultimate convolutional representation."""
        features = self.features(x)
        return features.flatten(start_dim=1)


def train_eval_classifier(
    data_root: str | Path,
    epochs: int = 10,
    batch_size: int = 256,
    seed: int = 42,
    validation_fraction: float = 0.1,
    device: Optional[torch.device] = None,
    save_path: Optional[str | Path] = None,
    width: int = 16,
    pool: int = 1,
) -> Tuple[FashionMNISTEvalClassifier, List[Dict[str, float]]]:
    """Train the semantic evaluator using only the FashionMNIST training split.

    The epoch with the best held-out training-split accuracy is kept; the test
    split is never used here.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dataset = datasets.FashionMNIST(
        root=str(data_root),
        train=True,
        download=True,
        transform=build_transform(image_size=32),
    )
    indices_by_label = {label: [] for label in range(10)}
    for index, label in enumerate(dataset.targets.tolist()):
        indices_by_label[int(label)].append(index)

    generator = torch.Generator().manual_seed(seed)
    train_indices = []
    validation_indices = []
    for label_indices in indices_by_label.values():
        order = torch.randperm(len(label_indices), generator=generator).tolist()
        shuffled = [label_indices[index] for index in order]
        validation_count = max(1, round(len(shuffled) * validation_fraction))
        validation_indices.extend(shuffled[:validation_count])
        train_indices.extend(shuffled[validation_count:])

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=batch_size,
        shuffle=False,
    )

    model = FashionMNISTEvalClassifier(image_size=32, channels=1, width=width, pool=pool).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history: List[Dict[str, float]] = []
    best_accuracy = -1.0
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)
            train_count += labels.size(0)

        model.eval()
        correct = 0
        validation_count = 0
        with torch.no_grad():
            for images, labels in validation_loader:
                images, labels = images.to(device), labels.to(device)
                correct += (model(images).argmax(dim=1) == labels).sum().item()
                validation_count += labels.size(0)

        validation_accuracy = correct / validation_count
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss / train_count,
            "validation_accuracy": validation_accuracy,
        })
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Evaluator training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.to(device).eval()

    if save_path is not None:
        checkpoint_path = Path(save_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": best_state,
            "history": history,
            "config": {
                "epochs": epochs,
                "batch_size": batch_size,
                "seed": seed,
                "validation_fraction": validation_fraction,
                "width": width,
                "pool": pool,
                "best_validation_accuracy": best_accuracy,
                "image_size": 32,
                "channels": 1,
            },
        }, checkpoint_path)

    return model, history


def load_eval_classifier(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
) -> FashionMNISTEvalClassifier:
    """Load a saved evaluator checkpoint and return the classifier in eval mode."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=device)
    state_dict = payload.get("model_state_dict", payload)
    config = payload.get("config", {})  # checkpoints before `width` / `pool` existed used 16 and 1
    model = FashionMNISTEvalClassifier(
        image_size=32, channels=1, width=config.get("width", 16), pool=config.get("pool", 1)
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


# BASELINE TRAJECTORY GENERATORS

def _validate_steps(steps: int) -> None:
    if steps < 1:
        raise ValueError("steps must be at least 1")


@torch.no_grad()
def identity_trajectory(x_source: torch.Tensor, steps: int) -> List[torch.Tensor]:
    """
    Identity baseline: no transport.
    
    For all t ∈ [0, 1], x_t = x_0.
    Represents absence of any learned transformation.
    
    Args:
        x_source: [batch, channels, height, width]
        steps: number of time steps (inclusive, from 0 to 1)
    
    Returns:
        List of (steps+1) tensors, each [batch, channels, height, width]
    """
    _validate_steps(steps)
    trajectory = []
    for _ in range(steps + 1):
        trajectory.append(x_source.clone())
    return trajectory


@torch.no_grad()
def global_shift_trajectory(
    x_source: torch.Tensor,
    source_mean: torch.Tensor,
    target_mean: torch.Tensor,
    steps: int
) -> List[torch.Tensor]:
    """
    Global Shift baseline: class-level mean transport
    
    Uses only class statistics (mean images) without access to specific target sample.
    For t ∈ [0, 1]: x_t = x_0 + t * (μ_target - μ_source)
    
    This is a non-oracle baseline that does not use specific target image.
    It provides context for interpreting whether flow model learns anything
    beyond simple per-class statistics.
    
    Args:
        x_source: [batch, channels, height, width]
        source_mean: [1, channels, height, width] mean of source class
        target_mean: [1, channels, height, width] mean of target class
        steps: number of time steps
    
    Returns:
        List of (steps+1) tensors
    """
    _validate_steps(steps)
    trajectory = []
    diff = target_mean - source_mean
    
    for t in range(steps + 1):
        alpha = t / steps
        x_t = x_source + alpha * diff
        trajectory.append(x_t)
    
    return trajectory


@torch.no_grad()
def linear_interpolation(
    x_source: torch.Tensor,
    x_target: torch.Tensor,
    steps: int
) -> List[torch.Tensor]:
    """
    Linear pixel-space interpolation (oracle-style baseline).
    
    Directly interpolates between two specific images in pixel space.
    For t ∈ [0, 1]: x_t = (1 - t) * x_0 + t * x_1
    
    Oracle-style because it has access to specific target image x_1.
    Provides a strong reference for endpoint similarity but may not reflect
    path quality of learned flow.
    
    Args:
        x_source: [batch, channels, height, width]
        x_target: [batch, channels, height, width] (same batch size as source)
        steps: number of time steps
    
    Returns:
        List of (steps+1) tensors
    """
    _validate_steps(steps)
    trajectory = []
    
    for t in range(steps + 1):
        alpha = t / steps
        x_t = (1.0 - alpha) * x_source + alpha * x_target
        trajectory.append(x_t)
    
    return trajectory


@torch.no_grad()
def nn_matched_linear_trajectory(
    x_source: torch.Tensor,
    target_class_dataset: torch.Tensor,
    steps: int,
    device: torch.device,
    metric: str = "l2"
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """
    NN-matched Linear interpolation (oracle-style baseline).
    
    Instead of using an arbitrary target image, selects the nearest neighbor
    from the target class (in pixel space) and interpolates to that.
    
    For t ∈ [0, 1]: x_t = (1 - t) * x_0 + t * x_1_NN
    
    Oracle-style. Caveat: the pixel-space neighbor of a source image is the
    target-class image that looks most like the source (here: the most
    sneaker-like ankle boot). That image is often classified as the source
    class by the evaluator, so this reference stays close to the source and
    is a weak, near-identity baseline for semantic progression.
    
    Args:
        x_source: [batch, channels, height, width]
        target_class_dataset: [n_target, channels, height, width] all target samples
        steps: number of time steps
        device: torch device
        metric: distance metric ("l2" or "cosine")
    
    Returns:
        (trajectory: List of tensors, nearest_neighbor: selected target image)
    """
    _validate_steps(steps)
    # flatten for distance computation
    x_source_flat = x_source.view(x_source.size(0), -1)
    target_flat = target_class_dataset.view(target_class_dataset.size(0), -1)
    
    # compute pairwise distances
    if metric == "l2":
        distances = torch.cdist(x_source_flat.to(device), target_flat.to(device), p=2)
    elif metric == "cosine":
        distances = 1.0 - (
            F.normalize(x_source_flat.to(device), dim=1)
            @ F.normalize(target_flat.to(device), dim=1).T
        )
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    # select nearest neighbor for each sample in batch
    nn_indices = distances.argmin(dim=1)
    x_target_nn = target_class_dataset[nn_indices].to(x_source.device)
    
    # linear interpolation to NN
    trajectory = linear_interpolation(x_source, x_target_nn, steps)
    
    return trajectory, x_target_nn


# QUANTITATIVE METRICS FOR EVALUATION CRITERIA

@torch.no_grad()
def classifier_logits(eval_model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Compute FashionMNIST classifier logits
    
    Args:
        eval_model: trained FashionMNISTEvalClassifier
        x: [batch, channels, height, width]
    
    Returns:
        [batch, 10] logits
    """
    eval_model.eval()
    return eval_model(x)


@torch.no_grad()
def classifier_probs(eval_model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Compute FashionMNIST classifier probabilities (softmax)
    
    Args:
        eval_model: trained FashionMNISTEvalClassifier
        x: [batch, channels, height, width]
    
    Returns:
        [batch, 10] probabilities
    """
    logits = classifier_logits(eval_model, x)
    return F.softmax(logits, dim=1)


def _raw_evaluator_features(
    eval_model: nn.Module,
    images: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Extract unnormalized evaluator embeddings in bounded batches."""
    if images.ndim < 2 or images.size(0) == 0:
        raise ValueError("images must contain a non-empty batch")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    feature_extractor = getattr(eval_model, "extract_features", None)
    if not callable(feature_extractor):
        raise TypeError("eval_model must provide an extract_features method")

    eval_model.eval()
    features = []
    for start in range(0, images.size(0), batch_size):
        batch_features = feature_extractor(images[start:start + batch_size])
        if batch_features.ndim != 2 or batch_features.size(0) != min(
            batch_size, images.size(0) - start
        ):
            raise ValueError("extract_features must return a [batch, features] tensor")
        features.append(batch_features)
    return torch.cat(features, dim=0)


@torch.no_grad()
def compute_feature_center(
    eval_model: nn.Module,
    images: torch.Tensor,
    batch_size: int = 512,
) -> torch.Tensor:
    """Mean unnormalized evaluator embedding of a (training-split) reference set.

    The evaluator embedding is non-negative (ReLU + average pooling), so all
    embeddings share a large common component and raw cosine distances between
    any two images are close to zero. Subtracting this mean before normalizing
    removes the common component and makes the distances discriminative.
    """
    return _raw_evaluator_features(eval_model, images, batch_size).mean(dim=0)


@torch.no_grad()
def extract_evaluator_features(
    eval_model: nn.Module,
    images: torch.Tensor,
    batch_size: int = 512,
    center: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extract L2-normalized evaluator embeddings in bounded batches.

    If `center` is given (see `compute_feature_center`), it is subtracted from
    the raw embeddings before normalization.
    """
    features = _raw_evaluator_features(eval_model, images, batch_size)
    if center is not None:
        features = features - center.to(features.device)
    return F.normalize(features, p=2, dim=1)


@torch.no_grad()
def evaluate_feature_trajectory_metrics(
    trajectory: List[torch.Tensor],
    eval_model: nn.Module,
    target_reference_features: torch.Tensor,
    source_reference_features: torch.Tensor,
    batch_size: int = 512,
    feature_center: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Measure target alignment, pair-manifold support, preservation, and smoothness.

    All distances are cosine distances between L2-normalized frozen-evaluator
    embeddings. Reference features must come only from the training split and
    must have been extracted with the same `feature_center` that is passed here.
    """
    if len(trajectory) < 2:
        raise ValueError("trajectory must contain at least two points")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if target_reference_features.ndim != 2 or target_reference_features.size(0) == 0:
        raise ValueError("target_reference_features must be a non-empty 2D tensor")
    if source_reference_features.ndim != 2 or source_reference_features.size(0) == 0:
        raise ValueError("source_reference_features must be a non-empty 2D tensor")
    if target_reference_features.size(1) != source_reference_features.size(1):
        raise ValueError("Source and target reference feature dimensions must match")

    batch_count = trajectory[0].size(0)
    if any(state.size(0) != batch_count for state in trajectory):
        raise ValueError("All trajectory states must have the same batch size")
    images = torch.cat(trajectory, dim=0)
    features = extract_evaluator_features(
        eval_model, images, batch_size=batch_size, center=feature_center
    )
    if features.size(1) != target_reference_features.size(1):
        raise ValueError("Reference features must match evaluator feature dimensions")
    feature_curve = features.view(len(trajectory), batch_count, -1)

    target_bank = F.normalize(target_reference_features.to(features.device), p=2, dim=1)
    source_bank = F.normalize(source_reference_features.to(features.device), p=2, dim=1)
    pair_bank = torch.cat((source_bank, target_bank), dim=0)
    flat_features = feature_curve.flatten(start_dim=0, end_dim=1)

    def nearest_cosine_distance(reference_bank: torch.Tensor) -> torch.Tensor:
        nearest_similarities = []
        for start in range(0, flat_features.size(0), batch_size):
            similarities = flat_features[start:start + batch_size] @ reference_bank.T
            nearest_similarities.append(similarities.max(dim=1).values)
        return 1.0 - torch.cat(nearest_similarities).view(len(trajectory), batch_count)

    target_distance = nearest_cosine_distance(target_bank)
    # The nearest-reference distance saturates near 0 as soon as one training
    # image is similar (e.g. a sneaker-like boot); the centroid distance keeps
    # measuring how far the path is from the typical target-class embedding.
    target_centroid = F.normalize(target_bank.mean(dim=0, keepdim=True), p=2, dim=1)
    target_centroid_distance = 1.0 - (flat_features @ target_centroid.T).view(
        len(trajectory), batch_count
    )
    pair_reference_distance = nearest_cosine_distance(pair_bank)
    source_similarity = (feature_curve * feature_curve[0:1]).sum(dim=2)
    feature_step_distance = 1.0 - (feature_curve[1:] * feature_curve[:-1]).sum(dim=2)

    sample_metrics = []
    for index in range(batch_count):
        sample_metrics.append({
            "target_reference_distance": target_distance[:, index].cpu().tolist(),
            "target_centroid_distance": target_centroid_distance[:, index].cpu().tolist(),
            "source_feature_similarity": source_similarity[:, index].cpu().tolist(),
            "pair_reference_distance": pair_reference_distance[:, index].cpu().tolist(),
            "feature_step_distance": feature_step_distance[:, index].cpu().tolist(),
        })

    return {
        "target_reference_distance": target_distance.mean(dim=1).cpu().tolist(),
        "target_centroid_distance": target_centroid_distance.mean(dim=1).cpu().tolist(),
        "source_feature_similarity": source_similarity.mean(dim=1).cpu().tolist(),
        "pair_reference_distance": pair_reference_distance.mean(dim=1).cpu().tolist(),
        "feature_step_distance": feature_step_distance.mean(dim=1).cpu().tolist(),
        "sample_metrics": sample_metrics,
    }


def _rank_correlation_with_time(curves: torch.Tensor) -> torch.Tensor:
    """Spearman correlation between step index and value for curves [steps, batch].

    Ties receive their average rank. A constant curve has no trend and yields 0.
    """
    steps = curves.size(0)
    smaller = (curves.unsqueeze(0) < curves.unsqueeze(1)).sum(dim=1)
    equal = (curves.unsqueeze(0) == curves.unsqueeze(1)).sum(dim=1)
    ranks = smaller.float() + (equal.float() + 1.0) / 2.0
    time_ranks = torch.arange(1, steps + 1, dtype=ranks.dtype, device=ranks.device).unsqueeze(1)
    ranks = ranks - ranks.mean(dim=0, keepdim=True)
    time_ranks = time_ranks - time_ranks.mean()
    numerator = (ranks * time_ranks).sum(dim=0)
    denominator = ranks.pow(2).sum(dim=0).sqrt() * time_ranks.pow(2).sum().sqrt()
    return torch.where(
        denominator > 0, numerator / denominator.clamp_min(1e-12), torch.zeros_like(numerator)
    )


@dataclass
class TrajectoryMetrics:
    """
    Container for quantitative metrics along a trajectory.
    
    Each metric is a curve (list/array) indexed by time step t.
    This allows analysis of progression along the path, not just at endpoints
    """
    
    # semantic progression: how does target-class confidence evolve?
    target_confidence: List[float]  # P(target_class | x_t) for each t
    
    # tolerance-based flag (every step >= -0.01); it is also True for constant
    # curves, so interpret it together with target_confidence_trend
    target_confidence_monotonic: bool
    target_confidence_mean_change: float  # average step-wise change
    
    # semantic progression: class probability entropy (diversity)
    entropy_curve: List[float]  # entropy H(p(x_t)) for each t
    
    # classifier-confidence proxy; not a distributional plausibility guarantee
    max_class_confidence: List[float]  # max_k P(k | x_t)
    
    # source-class confidence and its non-negative endpoint drop
    source_confidence: List[float]  # P(source_class | x_t)
    source_confidence_drop: float  # non-negative drop from initial to final confidence
    
    # smoothness: local changes in class probabilities
    prob_gradient: List[float]  # ||p(x_t) - p(x_{t-1})||_2
    
    # endpoint metrics (for comparison)
    endpoint_target_confidence: float

    # Per-sample values support paired comparisons and confidence intervals.
    sample_metrics: List[Dict[str, object]] = field(default_factory=list)

    # Spearman correlation of step index and target confidence in [-1, 1];
    # +1 = consistently rising, 0 = no trend (e.g. constant), -1 = falling
    target_confidence_trend: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging/saving"""
        return {
            "target_confidence": self.target_confidence,
            "target_confidence_monotonic": self.target_confidence_monotonic,
            "target_confidence_mean_change": self.target_confidence_mean_change,
            "entropy_curve": self.entropy_curve,
            "max_class_confidence": self.max_class_confidence,
            "source_confidence": self.source_confidence,
            "source_confidence_drop": self.source_confidence_drop,
            "prob_gradient": self.prob_gradient,
            "endpoint_target_confidence": self.endpoint_target_confidence,
            "sample_metrics": self.sample_metrics,
            "target_confidence_trend": self.target_confidence_trend,
        }


@torch.no_grad()
def evaluate_trajectory_metrics(
    trajectory: List[torch.Tensor],
    eval_model: nn.Module,
    target_label: int,
    source_label: Optional[int] = None,
    device: Optional[torch.device] = None
) -> TrajectoryMetrics:
    """
    Compute quantitative metrics for a trajectory against multiple evaluation criteria.
    
    Implements quantitative versions of:
    - Semantic Progression: via entropy and target-class confidence changes
    - Target Alignment & Consistency: tolerance-based monotonicity flag and
      Spearman trend of target confidence over time
    - Source-class confidence drop between trajectory endpoints
    - Classifier-confidence proxy (not a data-distribution or OOD score)
    - Smoothness: probability gradient between steps
    
    Args:
        trajectory: List of [batch, channels, height, width] tensors
        eval_model: trained FashionMNISTEvalClassifier
        target_label: target class index (0-9 for FashionMNIST)
        source_label: source class index (optional, for preservation analysis)
        device: torch device (if None, uses trajectory device)
    
    Returns:
        TrajectoryMetrics dataclass with curves and scalar summaries
    """
    if len(trajectory) < 2:
        raise ValueError("trajectory must contain at least two points")
    if not 0 <= target_label < 10:
        raise ValueError("target_label must be between 0 and 9")
    if source_label is not None and not 0 <= source_label < 10:
        raise ValueError("source_label must be between 0 and 9")
    if device is None:
        device = trajectory[0].device
    
    # compute class probabilities for all steps
    probs_list = []
    for x_t in trajectory:
        probs = classifier_probs(eval_model, x_t.to(device))
        probs_list.append(probs)
    
    # stack into [steps, batch, 10]
    probs = torch.stack(probs_list, dim=0)  # [steps, batch, 10]
    mean_probs = probs.mean(dim=1)
    
    # ========== SEMANTIC PROGRESSION ==========
    # target-class confidence curve
    target_confidence = mean_probs[:, target_label].cpu().numpy().tolist()
    
    # entropy curve (diversity of predictions)
    entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=2).mean(dim=1)
    entropy_curve = entropy.cpu().numpy().tolist()
    
    # ========== target alignment & consistency ==========
    # check monotonicity: does target confidence increase consistently?
    target_conf_tensor = mean_probs[:, target_label]
    diffs = target_conf_tensor[1:] - target_conf_tensor[:-1]
    target_confidence_monotonic = bool((diffs >= -0.01).all().item())  # allow small jitter
    target_confidence_mean_change = float(diffs.mean().item())
    target_confidence_trend = float(
        _rank_correlation_with_time(target_conf_tensor.unsqueeze(1))[0].item()
    )
    
    # ========== classifier-confidence proxy ==========
    max_class_confidence = probs.max(dim=2).values.mean(dim=1).cpu().numpy().tolist()
    
    # ========== PRESERVATION ==========
    source_confidence = []
    source_confidence_drop = 0.0
    if source_label is not None:
        source_confidence = mean_probs[:, source_label].cpu().numpy().tolist()
        # Measure the non-negative drop in source-class confidence.
        initial_source_conf = source_confidence[0]
        final_source_conf = source_confidence[-1]
        source_confidence_drop = float(max(0, initial_source_conf - final_source_conf))
    
    # ========== SMOOTHNESS ==========
    # L2 distance in probability space between consecutive steps
    prob_gradient = (
        (probs[1:] - probs[:-1]).norm(p=2, dim=2).mean(dim=1).cpu().numpy().tolist()
    )

    per_sample_target = probs[:, :, target_label]
    per_sample_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=2)
    per_sample_max_confidence = probs.max(dim=2).values
    per_sample_prob_gradient = (
        (probs[1:] - probs[:-1]).norm(p=2, dim=2)
    )
    per_sample_source = (
        probs[:, :, source_label] if source_label is not None else None
    )
    per_sample_trend = _rank_correlation_with_time(per_sample_target)
    sample_metrics = []
    for index in range(probs.size(1)):
        target_curve = per_sample_target[:, index]
        target_diffs = target_curve[1:] - target_curve[:-1]
        sample_metrics.append({
            "target_confidence": target_curve.cpu().tolist(),
            "target_confidence_monotonic": bool((target_diffs >= -0.01).all().item()),
            "target_confidence_mean_change": float(target_diffs.mean().item()),
            "target_confidence_trend": float(per_sample_trend[index].item()),
            "entropy_curve": per_sample_entropy[:, index].cpu().tolist(),
            "max_class_confidence": per_sample_max_confidence[:, index].cpu().tolist(),
            "source_confidence": (
                per_sample_source[:, index].cpu().tolist()
                if per_sample_source is not None
                else []
            ),
            "source_confidence_drop": (
                float(max(
                    0.0,
                    per_sample_source[0, index].item()
                    - per_sample_source[-1, index].item(),
                ))
                if per_sample_source is not None
                else 0.0
            ),
            "prob_gradient": per_sample_prob_gradient[:, index].cpu().tolist(),
            "endpoint_target_confidence": float(target_curve[-1].item()),
        })
    
    # ========== ENDPOINT ==========
    endpoint_target_confidence = float(target_confidence[-1])
    
    return TrajectoryMetrics(
        target_confidence=target_confidence,
        target_confidence_monotonic=target_confidence_monotonic,
        target_confidence_mean_change=target_confidence_mean_change,
        entropy_curve=entropy_curve,
        max_class_confidence=max_class_confidence,
        source_confidence=source_confidence if source_label is not None else [],
        source_confidence_drop=source_confidence_drop,
        prob_gradient=prob_gradient,
        endpoint_target_confidence=endpoint_target_confidence,
        sample_metrics=sample_metrics,
        target_confidence_trend=target_confidence_trend,
    )


# PIXEL-SPACE SMOOTHNESS METRICS

@torch.no_grad()
def trajectory_pixel_smoothness(trajectory: List[torch.Tensor]) -> Dict[str, object]:
    """
    Evaluate pixel-space smoothness of a trajectory
    
    Smoothness criterion: no abrupt local changes or discontinuities
    
    Measures:
    - Mean L2 distance between consecutive frames
    - Max L2 distance (largest jump)
    - Variance of step sizes (consistency)
    
    Args:
        trajectory: List of [batch, channels, height, width]
    
    Returns:
        Dict with aggregate and per-sample smoothness metrics
    """
    if len(trajectory) < 2:
        raise ValueError("trajectory must contain at least two points")
    step_sizes = []
    per_sample_step_sizes = []
    
    for i in range(1, len(trajectory)):
        x_prev = trajectory[i-1]
        x_curr = trajectory[i]
        
        # L2 distance in pixel space
        sample_delta = (x_curr - x_prev).flatten(start_dim=1).norm(p=2, dim=1)
        step_sizes.append(sample_delta.mean().item())
        per_sample_step_sizes.append(sample_delta.cpu().tolist())
    
    step_sizes = np.array(step_sizes)
    
    return {
        "mean_step_size": float(np.mean(step_sizes)),
        "max_step_size": float(np.max(step_sizes)),
        "step_size_std": float(np.std(step_sizes)),
        "step_sizes": step_sizes.tolist(),
        "per_sample_step_sizes": per_sample_step_sizes,
    }


# INTEGRATION ERROR

@torch.no_grad()
def integration_convergence(
    flow_model,
    x_source: torch.Tensor,
    eval_model: nn.Module,
    target_label: int,
    step_counts: Tuple[int, ...] = (10, 25, 50, 100, 200),
    reference_steps: int = 400,
    reference_method: str = "heun",
) -> List[Dict[str, float]]:
    """Compare Euler trajectories of different step counts with a fine reference.

    The reference is a second-order (Heun) solution with `reference_steps`
    steps, so every Euler grid (which must divide `reference_steps`) is compared
    at the same times t. For each step count the mean per-sample L2 error is
    reported at the endpoint and averaged over all time points, relative to the
    mean L2 distance the reference travels, together with the change in the
    evaluator's endpoint target confidence.
    """
    if not step_counts:
        raise ValueError("step_counts must not be empty")
    for steps in step_counts:
        _validate_steps(steps)
        if reference_steps % steps != 0:
            raise ValueError("reference_steps must be a multiple of every step count")

    reference = flow_model.sample(x_source, steps=reference_steps, method=reference_method)
    reference_end = reference[-1]
    travelled = (reference_end - x_source).flatten(start_dim=1).norm(dim=1).mean().item()
    reference_confidence = classifier_probs(eval_model, reference_end)[:, target_label]

    rows = []
    for steps in step_counts:
        trajectory = flow_model.sample(x_source, steps=steps, method="euler")
        stride = reference_steps // steps
        path_errors = torch.stack([
            (state - reference[index * stride]).flatten(start_dim=1).norm(dim=1)
            for index, state in enumerate(trajectory)
        ])
        endpoint_error = path_errors[-1].mean().item()
        endpoint_confidence = classifier_probs(eval_model, trajectory[-1])[:, target_label]
        rows.append({
            "steps": steps,
            "endpoint_l2_error": endpoint_error,
            "endpoint_relative_error": endpoint_error / travelled,
            "path_l2_error": path_errors.mean().item(),
            "path_relative_error": path_errors.mean().item() / travelled,
            "endpoint_confidence_abs_difference": (
                (endpoint_confidence - reference_confidence).abs().mean().item()
            ),
            "reference_distance_travelled": travelled,
        })
    return rows


# PATH GEOMETRY AND ENDPOINT DISTRIBUTION

def _stack_trajectory(trajectory) -> torch.Tensor:
    """Return a trajectory (list of tensors or tensor) as [steps+1, batch, ...]"""
    if isinstance(trajectory, torch.Tensor):
        return trajectory
    return torch.stack(list(trajectory), dim=0)


@torch.no_grad()
def trajectory_straightness(trajectory) -> Dict[str, torch.Tensor]:
    """
    Straightness of each pixel-space path.

    straightness = ||x_1 - x_0|| / sum_k ||x_(k+1) - x_k||, so 1 is a straight
    line and smaller values are more curved. A path of length 0 (identity) is
    reported as 1 and carries no information.

    Returns per-sample tensors `straightness`, `path_length`, `displacement`.
    """
    states = _stack_trajectory(trajectory).flatten(start_dim=2)
    path_length = (states[1:] - states[:-1]).norm(dim=2).sum(dim=0)
    displacement = (states[-1] - states[0]).norm(dim=1)
    straightness = torch.where(
        path_length > 1e-12,
        displacement / path_length.clamp_min(1e-12),
        torch.ones_like(path_length),
    )
    return {
        "straightness": straightness,
        "path_length": path_length,
        "displacement": displacement,
    }


@torch.no_grad()
def displacement_decomposition(trajectory, mean_shift: torch.Tensor) -> Dict[str, object]:
    """
    How much of the total displacement d_i = x_1 - x_0 is the same for every source?

    The global-shift baseline moves every source by `mean_shift` = mu_target - mu_source.
    Per sample this reports the cosine between d_i and `mean_shift` and the
    coefficient c_i = <d_i, m> / <m, m> (1 = as far along m as the baseline).
    `source_specific_share` = sum_i ||d_i - mean(d)||^2 / sum_i ||d_i||^2 is the
    share of displacement energy that differs between sources (0 for the
    global-shift baseline, 0 for a path that does not move).
    """
    states = _stack_trajectory(trajectory)
    displacement = (states[-1] - states[0]).flatten(start_dim=1)
    shift = mean_shift.flatten().to(displacement)
    cosine = F.cosine_similarity(displacement, shift.expand_as(displacement), dim=1)
    coefficient = (displacement @ shift) / shift.dot(shift).clamp_min(1e-12)
    total_energy = displacement.pow(2).sum()
    specific_energy = (displacement - displacement.mean(dim=0, keepdim=True)).pow(2).sum()
    share = (specific_energy / total_energy).item() if total_energy > 1e-12 else 0.0
    return {
        "cosine_to_mean_shift": cosine,
        "mean_shift_coefficient": coefficient,
        "source_specific_share": share,
    }


def source_similarity_at_target_confidence(
    target_confidence: torch.Tensor,
    source_similarity: torch.Tensor,
    levels,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Source similarity at the first time each path reaches a target confidence.

    A path that ends at a lower target confidence is closer to its source
    simply because it travelled less. Comparing paths at equal target
    confidence removes this effect.

    Args:
        target_confidence: [batch, steps+1] P(target | x_t)
        source_similarity: [batch, steps+1] similarity to the sample's own start
        levels: target-confidence thresholds

    Returns:
        similarity [batch, levels] (NaN where the level is never reached) and
        reached [batch, levels] (bool)
    """
    confidence = torch.as_tensor(target_confidence, dtype=torch.float64)
    similarity = torch.as_tensor(source_similarity, dtype=torch.float64)
    if confidence.shape != similarity.shape or confidence.ndim != 2:
        raise ValueError("target_confidence and source_similarity must both be [batch, steps+1]")
    threshold = torch.as_tensor(list(levels), dtype=torch.float64)
    crossed = confidence.unsqueeze(2) >= threshold.view(1, 1, -1)
    reached = crossed.any(dim=1)
    first = crossed.to(torch.int64).argmax(dim=1)
    values = similarity.gather(1, first)
    values = torch.where(reached, values, torch.full_like(values, float("nan")))
    return values, reached


def frechet_distance(features_a: torch.Tensor, features_b: torch.Tensor) -> float:
    """
    Frechet distance between Gaussians fitted to two feature sets [n, d]

    ||mu_a - mu_b||^2 + tr(S_a + S_b - 2 (S_a S_b)^(1/2)), computed with
    symmetric eigendecompositions. The estimate is biased upwards for small n,
    so compare values obtained with the same n.
    """
    a = features_a.detach().cpu().double().numpy()
    b = features_b.detach().cpu().double().numpy()
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("features must be [n, d] with equal d")
    if len(a) < 2 or len(b) < 2:
        raise ValueError("at least two feature vectors per set are required")
    covariance_a = np.cov(a, rowvar=False)
    covariance_b = np.cov(b, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_a)
    root_a = (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ eigenvectors.T
    middle = root_a @ covariance_b @ root_a
    root_trace = np.sqrt(np.clip(np.linalg.eigvalsh((middle + middle.T) / 2), 0.0, None)).sum()
    mean_gap = a.mean(axis=0) - b.mean(axis=0)
    return float(
        mean_gap @ mean_gap + np.trace(covariance_a) + np.trace(covariance_b) - 2.0 * root_trace
    )


# ROBUSTNESS EVALUATION

@torch.no_grad()
def intraclass_robustness_test(
    flow_model,
    eval_model: nn.Module,
    test_dataset,
    test_label_index: Dict[int, List[int]],
    source_label: int,
    target_label: int,
    n_pairs: int = 10,
    steps: int = 30,
    device: Optional[torch.device] = None
) -> Dict[str, List]:
    """
    Robustness evaluation: how consistent is semantic behavior across different
    source-target pairs of the same classes?
    
    For a given source-target class pair, sample multiple pairs of actual images
    from those classes and evaluate whether semantic properties are consistent
    (not just successful for one lucky pair).
    
    Args:
        flow_model: trained flow model with a .sample() method
        eval_model: FashionMNISTEvalClassifier
        test_dataset: full FashionMNIST test set
        test_label_index: Dict[int, List[int]] mapping class -> image indices
        source_label: source class
        target_label: target class
        n_pairs: number of source-target pairs to test
        steps: trajectory steps
        device: torch device
    
    Returns:
        Dict with results per method:
        {
            'method_name': [metrics_per_pair],
            ...
        }
    """
    if n_pairs < 1:
        raise ValueError("n_pairs must be at least 1")
    _validate_steps(steps)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    results = {
        'identity': [],
        'linear_oracle': [],
        'flow': [],
    }
    
    for _ in range(n_pairs):
        # Sample random pair
        idx_source = random.choice(test_label_index[source_label])
        idx_target = random.choice(test_label_index[target_label])
        
        x_source, _ = test_dataset[idx_source]
        x_target, _ = test_dataset[idx_target]
        
        x_source = x_source.unsqueeze(0).to(device)
        x_target = x_target.unsqueeze(0).to(device)
        
        # generate baselines
        traj_identity = identity_trajectory(x_source, steps)
        traj_linear = linear_interpolation(x_source, x_target, steps)
        
        traj_flow = flow_model.sample(x_source, steps=steps)
        
        # evaluate each
        for name, traj in [
            ('identity', traj_identity),
            ('linear_oracle', traj_linear),
            ('flow', traj_flow),
        ]:
            metrics = evaluate_trajectory_metrics(
                traj, eval_model, target_label, source_label, device
            )
            results[name].append({
                'endpoint_acc': metrics.endpoint_target_confidence,
                'monotonic': metrics.target_confidence_monotonic,
                'mean_change': metrics.target_confidence_mean_change,
            })
    
    return results


# COMPARATIVE ANALYSIS

@torch.no_grad()
def compare_trajectories(
    trajectories: Dict[str, List[torch.Tensor]],
    eval_model: nn.Module,
    target_label: int,
    source_label: Optional[int] = None,
    device: Optional[torch.device] = None
) -> Dict[str, TrajectoryMetrics]:
    """
    Evaluate multiple trajectories (e.g., different methods) using the same
    metrics for direct comparison

    Args:
        trajectories: Dict[method_name, trajectory]
        eval_model: FashionMNISTEvalClassifier
        target_label: target class
        source_label: source class (optional)
        device: torch device
    
    Returns:
        Dict[method_name, TrajectoryMetrics]
    """
    results = {}
    for name, traj in trajectories.items():
        metrics = evaluate_trajectory_metrics(traj, eval_model, target_label, source_label, device)
        results[name] = metrics
    
    return results


def summarize_comparison(comparison_results: Dict[str, TrajectoryMetrics]) -> Dict[str, Dict]:
    """
    Create a summary table from comparison results
    
    Extracts key scalar metrics for easy comparison across methods
    
    Args:
        comparison_results: output of compare_trajectories
    
    Returns:
        Dict[method_name, Dict[metric_name, value]]
    """
    summary = {}
    
    for method_name, metrics in comparison_results.items():
        summary[method_name] = {
            'endpoint_target_conf': metrics.endpoint_target_confidence,
            'target_conf_monotonic': metrics.target_confidence_monotonic,
            'target_conf_mean_change': metrics.target_confidence_mean_change,
            'source_confidence_drop': metrics.source_confidence_drop,
            'mean_entropy': np.mean(metrics.entropy_curve) if metrics.entropy_curve else 0.0,
            'mean_max_class_conf': np.mean(metrics.max_class_confidence),
            'mean_prob_gradient': np.mean(metrics.prob_gradient) if metrics.prob_gradient else 0.0,
        }
    
    return summary
