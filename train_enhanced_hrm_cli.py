#!/usr/bin/env python3
"""
Enhanced HRM Training Script with CLI Support
Supports arguments like: python train_enhanced_hrm_cli.py data_path=data/arc-aug-1000 global_batch_size=32 epochs=100
"""

import os
import sys
import torch
import numpy as np
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import math
import yaml
import shutil

import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

import tqdm
import wandb
import coolname
import hydra
import pydantic
from omegaconf import DictConfig

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hrm.hrm_enhanced_v1 import EnhancedHierarchicalReasoningModel
from utils.cpu_adam_atan2 import AdamATan2
from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig, PuzzleDatasetMetadata
import torch.nn.functional as F


class EnhancedHRMLossConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')
    
    name: str = "enhanced_hrm_loss"


class EnhancedHRMArchConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')

    name: str = "enhanced_hrm_v1"
    loss: EnhancedHRMLossConfig = EnhancedHRMLossConfig()


class EnhancedHRMPretrainConfig(pydantic.BaseModel):
    # Config
    arch: EnhancedHRMArchConfig = EnhancedHRMArchConfig()
    
    # Data
    data_path: str = "data/arc-aug-1000"

    # Model hyperparams
    vocab_size: int = 1000
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    seq_len: int = 81
    num_puzzle_identifiers: int = 200000  # Increased to handle larger puzzle IDs
    grid_size: int = 9
    num_colors: int = 10

    # Training hyperparams
    global_batch_size: int = 32
    epochs: int = 1000
    eval_interval: int = 100

    lr: float = 1e-4
    lr_min_ratio: float = 1.0
    lr_warmup_steps: int = 2000

    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95

    # Names
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    checkpoint_path: Optional[str] = None

    # Extras
    seed: int = 0
    checkpoint_every_eval: bool = True
    eval_save_outputs: List[str] = []


@dataclass
class EnhancedHRMTrainState:
    model: nn.Module
    optimizer: torch.optim.Optimizer
    carry: Any
    step: int
    total_steps: int


def create_dataloader(config: EnhancedHRMPretrainConfig, split: str, rank: int, world_size: int, **kwargs):
    """Create dataloader for Enhanced HRM training."""
    dataset = PuzzleDataset(PuzzleDatasetConfig(
        seed=config.seed,
        dataset_path=config.data_path,
        rank=rank,
        num_replicas=world_size,
        **kwargs
    ), split=split)
    
    dataloader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=1,
        prefetch_factor=8,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )
    
    return dataloader, dataset.metadata


def init_train_state(config: EnhancedHRMPretrainConfig, metadata: PuzzleDatasetMetadata, world_size: int) -> EnhancedHRMTrainState:
    """Initialize training state for Enhanced HRM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Initialize model
    model = EnhancedHierarchicalReasoningModel(
        vocab_size=config.vocab_size,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        seq_len=config.seq_len,
        batch_size=config.global_batch_size,
        num_puzzle_identifiers=config.num_puzzle_identifiers,
        grid_size=config.grid_size,
        num_colors=config.num_colors
    ).to(device)
    
    # Initialize optimizer
    optimizer = AdamATan2(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2)
    )
    
    # Initialize carry
    carry = model.initial_carry({
        'inputs': torch.zeros(config.global_batch_size, config.seq_len, dtype=torch.long, device=device),
        'labels': torch.zeros(config.global_batch_size, config.seq_len, dtype=torch.long, device=device),
        'grid_input': torch.zeros(config.global_batch_size, config.grid_size, config.grid_size, dtype=torch.long, device=device),
        'puzzle_identifiers': torch.zeros(config.global_batch_size, dtype=torch.long, device=device)
    })
    
    # Calculate total steps
    total_steps = config.epochs * config.global_batch_size
    
    return EnhancedHRMTrainState(
        model=model,
        optimizer=optimizer,
        carry=carry,
        step=0,
        total_steps=total_steps
    )


def train_batch(config: EnhancedHRMPretrainConfig, train_state: EnhancedHRMTrainState, batch: Dict[str, torch.Tensor], global_batch_size: int, rank: int, world_size: int) -> Optional[Dict[str, float]]:
    """Train a single batch."""
    device = next(train_state.model.parameters()).device
    
    # Move batch to device and ensure proper data types
    processed_batch = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device)
            # Ensure labels are Long type for cross-entropy
            if k == 'labels':
                v = v.long()
            processed_batch[k] = v
        else:
            processed_batch[k] = v
    
    # Forward pass
    train_state.model.train()
    
    # Initialize carry for this batch
    carry = train_state.model.initial_carry(processed_batch)
    
    # Forward pass through model
    carry, loss, metrics, outputs, finished = train_state.model(carry, processed_batch)
    
    # Backward pass
    train_state.optimizer.zero_grad()
    loss.backward()
    train_state.optimizer.step()
    
    train_state.step += 1
    
    # Return metrics for logging
    return {
        'loss': loss.item(),
        'step': train_state.step,
        'lr': train_state.optimizer.param_groups[0]['lr']
    }


def evaluate(config: EnhancedHRMPretrainConfig, train_state: EnhancedHRMTrainState, eval_loader, eval_metadata: PuzzleDatasetMetadata, rank: int, world_size: int) -> Optional[Dict[str, float]]:
    """Evaluate the model."""
    device = next(train_state.model.parameters()).device
    train_state.model.eval()
    
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for set_name, batch, global_batch_size in eval_loader:
            # Move batch to device and ensure proper data types
            processed_batch = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    v = v.to(device)
                    # Ensure labels are Long type for cross-entropy
                    if k == 'labels':
                        v = v.long()
                    processed_batch[k] = v
                else:
                    processed_batch[k] = v
            
            # Initialize carry
            carry = train_state.model.initial_carry(processed_batch)
            
            # Forward pass
            carry, loss, metrics, outputs, finished = train_state.model(carry, processed_batch)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else float('inf')
    
    return {
        'val_loss': avg_loss,
        'eval_step': train_state.step
    }


def save_train_state(config: EnhancedHRMPretrainConfig, train_state: EnhancedHRMTrainState):
    """Save training state checkpoint."""
    os.makedirs(config.checkpoint_path, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': train_state.model.state_dict(),
        'optimizer_state_dict': train_state.optimizer.state_dict(),
        'config': config.model_dump(),
        'step': train_state.step,
        'total_steps': train_state.total_steps
    }
    
    checkpoint_file = os.path.join(config.checkpoint_path, f"checkpoint_step_{train_state.step}.pt")
    torch.save(checkpoint, checkpoint_file)
    print(f"💾 Checkpoint saved: {checkpoint_file}")


def save_code_and_config(config: EnhancedHRMPretrainConfig):
    """Save code and config for reproducibility."""
    if config.checkpoint_path is not None:
        os.makedirs(config.checkpoint_path, exist_ok=True)
        
        # Save config
        config_file = os.path.join(config.checkpoint_path, "config.yaml")
        with open(config_file, 'w') as f:
            yaml.dump(config.model_dump(), f, default_flow_style=False)
        
        # Save code
        code_dir = os.path.join(config.checkpoint_path, "code")
        if os.path.exists(code_dir):
            shutil.rmtree(code_dir)
        shutil.copytree(".", code_dir, ignore=shutil.ignore_patterns(
            "checkpoints", "__pycache__", "*.pyc", ".git", "wandb", "*.pt"
        ))


def load_synced_config(hydra_config: DictConfig, rank: int, world_size: int) -> EnhancedHRMPretrainConfig:
    """Load and sync configuration across distributed processes."""
    objects = [None]
    if rank == 0:
        config = EnhancedHRMPretrainConfig(**hydra_config)  # type: ignore

        # Naming
        if config.project_name is None:
            config.project_name = f"Enhanced-HRM-{os.path.basename(config.data_path).capitalize()}"
        if config.run_name is None:
            config.run_name = f"{config.arch.name} {coolname.generate_slug(2)}"
        if config.checkpoint_path is None:
            config.checkpoint_path = os.path.join("checkpoints", config.project_name, config.run_name)

        objects = [config]

    if world_size > 1:
        dist.broadcast_object_list(objects, src=0)

    return objects[0]  # type: ignore


@hydra.main(config_path="config", config_name="cfg_enhanced_hrm", version_base=None)
def launch(hydra_config: DictConfig):
    """Main training launch function."""
    RANK = 0
    WORLD_SIZE = 1

    # Initialize distributed training if in distributed environment
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        RANK = dist.get_rank()
        WORLD_SIZE = dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        
    # Load sync'ed config
    config = load_synced_config(hydra_config, rank=RANK, world_size=WORLD_SIZE)

    # Seed RNGs
    torch.random.manual_seed(config.seed + RANK)

    # Dataset
    train_epochs_per_iter = config.eval_interval if config.eval_interval is not None else config.epochs
    total_iters = config.epochs // train_epochs_per_iter

    assert config.epochs % train_epochs_per_iter == 0, "Eval interval must be a divisor of total epochs."

    train_loader, train_metadata = create_dataloader(
        config, "train", test_set_mode=False, epochs_per_iter=train_epochs_per_iter, 
        global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE
    )
    eval_loader, eval_metadata = create_dataloader(
        config, "test", test_set_mode=True, epochs_per_iter=1, 
        global_batch_size=config.global_batch_size, rank=RANK, world_size=WORLD_SIZE
    )

    # Train state
    train_state = init_train_state(config, train_metadata, world_size=WORLD_SIZE)

    # Progress bar and logger
    progress_bar = None
    if RANK == 0:
        progress_bar = tqdm.tqdm(total=train_state.total_steps)
        
        # Initialize wandb
        try:
            wandb.init(
                project=config.project_name, 
                name=config.run_name, 
                config=config.model_dump(), 
                settings=wandb.Settings(_disable_stats=True)
            )
            wandb.log({"num_params": sum(x.numel() for x in train_state.model.parameters())}, step=0)
        except Exception as e:
            print(f"⚠️  Wandb initialization failed: {e}. Continuing without logging.")
        
        save_code_and_config(config)

    # Training Loop
    print(f"🚀 Starting Enhanced HRM training on {next(train_state.model.parameters()).device}")
    print(f"📊 Model parameters: {sum(p.numel() for p in train_state.model.parameters()):,}")
    print(f"🏗️  Architecture: {config.num_layers} layers, {config.hidden_dim} hidden, {config.num_heads} heads")
    print(f"🧩 Enhanced features: Object-centric processing, Graph networks, Constraint propagation")
    print(f"📁 Data path: {config.data_path}")
    print(f"📦 Batch size: {config.global_batch_size}, Epochs: {config.epochs}")
    print("=" * 80)

    for _iter_id in range(total_iters):
        print(f"[Rank {RANK}, World Size {WORLD_SIZE}]: Epoch {_iter_id * train_epochs_per_iter}")

        # Train Iter
        train_state.model.train()
        for set_name, batch, global_batch_size in train_loader:
            metrics = train_batch(config, train_state, batch, global_batch_size, rank=RANK, world_size=WORLD_SIZE)

            if RANK == 0 and metrics is not None:
                if wandb.run is not None:
                    wandb.log(metrics, step=train_state.step)
                progress_bar.update(train_state.step - progress_bar.n)

        # Evaluation
        train_state.model.eval()
        metrics = evaluate(config, train_state, eval_loader, eval_metadata, rank=RANK, world_size=WORLD_SIZE)

        if RANK == 0 and metrics is not None:
            if wandb.run is not None:
                wandb.log(metrics, step=train_state.step)
            print(f"📊 Epoch {_iter_id * train_epochs_per_iter}: Val Loss = {metrics['val_loss']:.4f}")
            
        # Checkpointing
        if RANK == 0 and (config.checkpoint_every_eval or (_iter_id == total_iters - 1)):
            save_train_state(config, train_state)

    # Finalize
    if dist.is_initialized():
        dist.destroy_process_group()
    if wandb.run is not None:
        wandb.finish()
    
    print("=" * 80)
    print("🎉 Enhanced HRM training completed successfully!")
    print("📈 Model is ready for production use!")


if __name__ == "__main__":
    launch()
