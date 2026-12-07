"""
Checkpoint Management System

This module provides systematic tracking of model checkpoints:
1. Training progress and best models (by validation loss)
2. Experiment metadata (when, how, what settings)
3. Complete training state for exact resumption

Goals:
- Avoid retraining with checkpoint resumption
- Track experiment configuration and outcomes
- Atomic saves that keep the previous checkpoint on failure
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch


# CHECKPOINT MANAGEMENT

@dataclass
class CheckpointMetadata:
    """
    Metadata for a checkpoint.
    
    Stored alongside checkpoint file to document:
    - Training configuration (model, data, hyperparameters)
    - Training progress (epochs, best loss, date)
    - Source/target setup
    """
    
    # training config
    model_profile: str                  # 'small', 'medium', 'large'
    source_class: int                   
    target_class: int                   
    batch_size: int
    learning_rate: float
    train_epochs: int
    early_stopping_patience: int
    
    # training progress
    epochs_completed: int               # how many epochs actually trained
    best_validation_loss: float
    final_training_loss: float
    
    # metadata
    created_at: str                     # ISO timestamp
    device_used: str                    # 'cuda', 'cpu'
    comment: Optional[str] = None       # user notes
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for JSON serialization"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CheckpointMetadata:
        """Create from dict"""
        return cls(**data)
    
    def save(self, metadata_path: Path):
        """Save metadata to JSON file"""
        with open(metadata_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, metadata_path: Path) -> CheckpointMetadata:
        """Load metadata from JSON file"""
        with open(metadata_path, 'r') as f:
            data = json.load(f)
        return cls.from_dict(data)


class CheckpointManager:
    """
    Manages checkpoint saving, loading, and metadata
    
    Features:
    - Structured checkpoint directory organization
    - Metadata tracking (config, progress, notes)
    - Best checkpoint detection (by validation loss)
    - Easy resumption from checkpoint
    - Prevent unnecessary retraining
    """
    
    def __init__(self, checkpoint_dir: str | Path):
        """
        Initialize checkpoint manager
        
        Args:
            checkpoint_dir: Base directory for storing checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    def get_checkpoint_path(self, run_name: str, checkpoint_type: str = 'best') -> Path:
        """
        Get path to a checkpoint
        
        Args:
            run_name: Name of run (e.g., 'fmnist_d2d_7_9_medium')
            checkpoint_type: 'best' or 'latest'
        
        Returns:
            Path to checkpoint file
        """
        if checkpoint_type not in {'best', 'latest'}:
            raise ValueError("checkpoint_type must be 'best' or 'latest'")
        suffix = f'checkpoint_{checkpoint_type}'
        return self.checkpoint_dir / f"{run_name}_{suffix}.pt"

    def get_periodic_checkpoint_path(self, run_name: str, epoch: int) -> Path:
        """Get the path for a numbered training snapshot."""
        if epoch < 1:
            raise ValueError("epoch must be at least 1")
        return self.checkpoint_dir / f"{run_name}_checkpoint_epoch_{epoch:04d}.pt"

    def get_metadata_path(self, run_name: str) -> Path:
        """Get path to metadata file"""
        return self.checkpoint_dir / f"{run_name}_metadata.json"

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        metadata: Optional[CheckpointMetadata],
        run_name: str,
        checkpoint_type: str = 'best',
        *,
        config: Optional[Dict[str, Any]] = None,
        train_history: Optional[list[float]] = None,
        val_history: Optional[list[float]] = None,
        extra: Optional[Dict[str, Any]] = None,
        epoch: Optional[int] = None,
        device_used: str = 'unknown',
    ) -> Path:
        """
        Save a model checkpoint and, when supplied, complete training state.
        
        Args:
            model: model to save
            optimizer: optimizer state (optional)
            metadata: checkpoint metadata; derived from config and extra for training snapshots
            run_name: name of run
            checkpoint_type: 'best' or 'latest'
            config: training configuration for resumable checkpoints
            train_history: per-epoch training losses
            val_history: per-epoch validation losses
            extra: training progress and scaler state
            epoch: save a numbered snapshot at this epoch instead of best/latest
            device_used: device used for training, included in derived metadata
        
        Returns:
            Path to saved checkpoint
        """
        direct_path = Path(run_name)
        is_direct_path = direct_path.suffix == ".pt"
        checkpoint_path = (
            direct_path
            if is_direct_path
            else (
                self.get_periodic_checkpoint_path(run_name, epoch)
                if epoch is not None
                else self.get_checkpoint_path(run_name, checkpoint_type)
            )
        )
        metadata_path = (
            checkpoint_path.with_name(f"{checkpoint_path.stem}_metadata.json")
            if is_direct_path
            else self.get_metadata_path(run_name)
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        train_history = train_history or []
        val_history = val_history or []
        extra = extra or {}
        if metadata is None and config is not None and extra and train_history:
            metadata = CheckpointMetadata(
                model_profile=str(config["model_profile"]),
                source_class=int(config["source_class"]),
                target_class=int(config["target_class"]),
                batch_size=int(config["batch_size"]),
                learning_rate=float(config["lr"]),
                train_epochs=int(config["train_epochs"]),
                early_stopping_patience=int(config["patience"]),
                epochs_completed=int(extra["epoch"]),
                best_validation_loss=float(extra["best_val_loss"]),
                final_training_loss=float(train_history[-1]),
                created_at=datetime.now().isoformat(timespec="seconds"),
                device_used=device_used,
            )

        checkpoint_data = {
            'model_state_dict': model.state_dict(),
            'metadata': metadata.to_dict() if metadata is not None else None,
        }
        if optimizer is not None:
            checkpoint_data['optimizer_state_dict'] = optimizer.state_dict()
        if config is not None:
            checkpoint_data.update(
                config=config,
                train_history=train_history,
                val_history=val_history,
                extra=extra,
            )

        with tempfile.NamedTemporaryFile(
            dir=checkpoint_path.parent,
            prefix=f".{checkpoint_path.name}.",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            torch.save(checkpoint_data, temporary_path)
            os.replace(temporary_path, checkpoint_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        if metadata is not None:
            metadata.save(metadata_path)
        return checkpoint_path
    
    def load_checkpoint(
        self,
        model: torch.nn.Module,
        run_name: str,
        checkpoint_type: str = 'best',
        device: Optional[torch.device] = None,
        load_optimizer: bool = False,
        optimizer: Optional[torch.optim.Optimizer] = None
    ) -> Dict[str, Any]:
        """
        Load checkpoint and metadata
        
        Args:
            model: model to load state into
            run_name: run name, or a direct path to a checkpoint file
            checkpoint_type: 'best' or 'latest'
            device: device to load to ('cuda', 'cpu', etc.)
            load_optimizer: whether to load optimizer state
            optimizer: optimizer to load state into (required if load_optimizer=True)
        
        Returns:
            Checkpoint payload plus the loaded 'model' and 'metadata' entries.
            Training checkpoints also include config, histories, and resume state.
            Metadata is None only for older checkpoints without embedded or sidecar metadata.
        """
        candidate_path = Path(run_name)
        checkpoint_path = (
            candidate_path
            if candidate_path.is_file()
            else self.get_checkpoint_path(run_name, checkpoint_type)
        )
        if candidate_path.is_file():
            run_stem = candidate_path.stem
            for suffix in ("_checkpoint_best", "_checkpoint_latest"):
                if run_stem.endswith(suffix):
                    run_stem = run_stem.removesuffix(suffix)
                    break
            else:
                run_stem = run_stem.rsplit("_checkpoint_epoch_", 1)[0]
            metadata_path = self.get_metadata_path(run_stem)
        else:
            metadata_path = self.get_metadata_path(run_name)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device or 'cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        metadata_data = checkpoint.get('metadata')
        if metadata_data is not None:
            metadata = CheckpointMetadata.from_dict(metadata_data)
        elif metadata_path.is_file():
            metadata = CheckpointMetadata.load(metadata_path)
        else:
            metadata = None

        result = {
            **checkpoint,
            'model': model,
            'metadata': metadata,
        }
        if load_optimizer:
            if optimizer is None:
                raise ValueError("optimizer required when load_optimizer=True")
            if 'optimizer_state_dict' not in checkpoint:
                raise ValueError(f"Checkpoint has no optimizer state: {checkpoint_path}")
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            result['optimizer'] = optimizer
        return result
    
    def load_metadata(self, run_name: str) -> CheckpointMetadata:
        """Load just metadata without loading model"""
        metadata_path = self.get_metadata_path(run_name)
        return CheckpointMetadata.load(metadata_path)
    
    def checkpoint_exists(self, run_name: str, checkpoint_type: str = 'best') -> bool:
        """Check if a checkpoint exists"""
        return self.get_checkpoint_path(run_name, checkpoint_type).exists()
    
    def list_checkpoints(self) -> Dict[str, Path]:
        """List all available checkpoints"""
        checkpoints = {}
        for checkpoint_file in self.checkpoint_dir.glob('*_checkpoint_best.pt'):
            run_name = checkpoint_file.stem.replace('_checkpoint_best', '')
            checkpoints[run_name] = checkpoint_file
        return checkpoints
