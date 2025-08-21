#!/usr/bin/env python3
"""
Training script for Enhanced HRM with all improvements integrated.
"""

import os
import sys
import torch
import hydra
from omegaconf import DictConfig
import tempfile
import shutil
import numpy as np
from typing import Dict, Any

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hrm.hrm_enhanced_v1 import EnhancedHierarchicalReasoningModel, EnhancedACTLossHead
from utils.cpu_adam_atan2 import AdamATan2
from models.sparse_embedding import CastedSparseEmbeddingSignSGD_Distributed


class EnhancedHRMTrainer:
    """
    Trainer for Enhanced HRM with all improvements.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model configuration
        self.vocab_size = config.get('vocab_size', 1000)
        self.hidden_dim = config.get('hidden_dim', 512)
        self.num_layers = config.get('num_layers', 6)
        self.num_heads = config.get('num_heads', 8)
        self.seq_len = config.get('seq_len', 81)  # 9x9 grid
        self.batch_size = config.get('batch_size', 4)
        self.num_puzzle_identifiers = config.get('num_puzzle_identifiers', 100)
        self.grid_size = config.get('grid_size', 9)
        self.num_colors = config.get('num_colors', 10)
        
        # Training configuration
        self.learning_rate = config.get('learning_rate', 1e-4)
        self.weight_decay = config.get('weight_decay', 1.0)
        self.epochs = config.get('epochs', 100)
        self.eval_interval = config.get('eval_interval', 10)
        
        # Initialize model
        self.model = EnhancedHierarchicalReasoningModel(
            vocab_size=self.vocab_size,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            seq_len=self.seq_len,
            batch_size=self.batch_size,
            num_puzzle_identifiers=self.num_puzzle_identifiers,
            grid_size=self.grid_size,
            num_colors=self.num_colors
        ).to(self.device)
        
        # Initialize loss head
        self.loss_head = EnhancedACTLossHead(self.model).to(self.device)
        
        # Initialize optimizers - use standard optimizer for testing
        self.optimizers = [
            AdamATan2(
                self.model.parameters(),
                lr=0,  # Will be set by scheduler
                weight_decay=self.weight_decay,
                betas=(config.get('beta1', 0.9), config.get('beta2', 0.95))
            )
        ]
        
        # Learning rate schedulers
        self.schedulers = []
        for optimizer in self.optimizers:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.epochs, eta_min=1e-6
            )
            self.schedulers.append(scheduler)
        
        # Training state
        self.step = 0
        self.epoch = 0
        
    def create_dummy_batch(self) -> Dict[str, torch.Tensor]:
        """
        Create a dummy batch for testing.
        
        Returns:
            batch: batch dictionary
        """
        # Create dummy input IDs
        input_ids = torch.randint(0, self.vocab_size, (self.batch_size, self.seq_len))
        
        # Create dummy grid input (Sudoku-like) - ensure values are within valid range
        grid_input = torch.randint(0, min(self.num_colors, 10), (self.batch_size, self.grid_size, self.grid_size))
        
        # Create dummy labels
        labels = input_ids.clone()
        
        # Create dummy puzzle IDs
        puzzle_ids = torch.randint(0, self.num_puzzle_identifiers, (self.batch_size,))
        
        return {
            'input_ids': input_ids.to(self.device),
            'labels': labels.to(self.device),
            'grid_input': grid_input.to(self.device),
            'puzzle_ids': puzzle_ids.to(self.device)
        }
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: batch dictionary
            
        Returns:
            metrics: training metrics
        """
        self.model.train()
        
        # Initialize carry
        carry = self.model.initial_carry(batch)
        
        # Forward pass
        carry, loss, metrics, outputs, finished = self.loss_head(carry, batch)
        
        # Backward pass
        loss.backward()
        
        # Update optimizers
        for optimizer in self.optimizers:
            optimizer.step()
            optimizer.zero_grad()
        
        # Update learning rates
        for scheduler in self.schedulers:
            scheduler.step()
        
        self.step += 1
        
        return {
            'loss': loss.item(),
            'step': self.step,
            'lr': self.optimizers[0].param_groups[0]['lr']
        }
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate model on validation data.
        
        Returns:
            metrics: evaluation metrics
        """
        self.model.eval()
        
        with torch.no_grad():
            # Create dummy validation batch
            val_batch = self.create_dummy_batch()
            
            # Initialize carry
            carry = self.model.initial_carry(val_batch)
            
            # Forward pass
            carry, loss, metrics, outputs, finished = self.loss_head(carry, val_batch)
            
            # Get memory stats
            memory_stats = self.model.h_blocks[0].memory.get_memory_stats()
            
            # Get core stats
            core_stats = self.model.h_blocks[0].meta_orchestrator.get_core_stats()
        
        return {
            'val_loss': loss.item(),
            'memory_utilization': memory_stats['utilization'],
            'memory_size': memory_stats['current_size'],
            'core_success_rate': core_stats.get('constraint_propagator', {}).get('success_rate', 0.0)
        }
    
    def train(self):
        """
        Main training loop.
        """
        print(f"Starting Enhanced HRM training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.epochs):
            self.epoch = epoch
            
            # Training
            train_metrics = self.train_step(self.create_dummy_batch())
            
            # Logging
            if epoch % 10 == 0:
                print(f"Epoch {epoch}/{self.epochs}: Loss = {train_metrics['loss']:.4f}, "
                      f"LR = {train_metrics['lr']:.2e}")
            
            # Evaluation
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluate()
                print(f"Validation: Loss = {val_metrics['val_loss']:.4f}, "
                      f"Memory = {val_metrics['memory_size']}, "
                      f"Core Success = {val_metrics['core_success_rate']:.3f}")
            
            # Save checkpoint
            if epoch % 50 == 0:
                self.save_checkpoint(f"enhanced_hrm_epoch_{epoch}.pt")
        
        print("Training completed!")
    
    def save_checkpoint(self, filename: str):
        """
        Save model checkpoint.
        
        Args:
            filename: checkpoint filename
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'loss_head_state_dict': self.loss_head.state_dict(),
            'optimizer_states': [opt.state_dict() for opt in self.optimizers],
            'scheduler_states': [sched.state_dict() for sched in self.schedulers],
            'config': self.config,
            'step': self.step,
            'epoch': self.epoch
        }
        
        torch.save(checkpoint, filename)
        print(f"Checkpoint saved: {filename}")
    
    def load_checkpoint(self, filename: str):
        """
        Load model checkpoint.
        
        Args:
            filename: checkpoint filename
        """
        checkpoint = torch.load(filename, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.loss_head.load_state_dict(checkpoint['loss_head_state_dict'])
        
        for i, opt_state in enumerate(checkpoint['optimizer_states']):
            self.optimizers[i].load_state_dict(opt_state)
        
        for i, sched_state in enumerate(checkpoint['scheduler_states']):
            self.schedulers[i].load_state_dict(sched_state)
        
        self.step = checkpoint['step']
        self.epoch = checkpoint['epoch']
        
        print(f"Checkpoint loaded: {filename}")


def main():
    """
    Main training function.
    """
    # Configuration
    config = {
        'vocab_size': 1000,
        'hidden_dim': 512,
        'num_layers': 6,
        'num_heads': 8,
        'seq_len': 81,
        'batch_size': 4,
        'num_puzzle_identifiers': 100,
        'grid_size': 9,
        'num_colors': 10,
        'learning_rate': 1e-4,
        'weight_decay': 1.0,
        'puzzle_emb_weight_decay': 1.0,
        'beta1': 0.9,
        'beta2': 0.95,
        'epochs': 100,
        'eval_interval': 10
    }
    
    # Create trainer
    trainer = EnhancedHRMTrainer(config)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
