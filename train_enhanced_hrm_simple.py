#!/usr/bin/env python3
"""
Simplified training script for Enhanced HRM - focuses on core functionality.
"""

import os
import sys
import torch
import numpy as np
from typing import Dict, Any

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.hrm.hrm_enhanced_v1 import EnhancedHierarchicalReasoningModel, EnhancedACTLossHead
from utils.cpu_adam_atan2 import AdamATan2


class SimpleEnhancedHRMTrainer:
    """
    Simplified trainer for Enhanced HRM without complex memory operations.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model configuration
        self.vocab_size = config.get('vocab_size', 1000)
        self.hidden_dim = config.get('hidden_dim', 256)  # Smaller for testing
        self.num_layers = config.get('num_layers', 2)    # Fewer layers for testing
        self.num_heads = config.get('num_heads', 4)
        self.seq_len = config.get('seq_len', 81)
        self.batch_size = config.get('batch_size', 2)
        self.num_puzzle_identifiers = config.get('num_puzzle_identifiers', 100)
        self.grid_size = config.get('grid_size', 9)
        self.num_colors = config.get('num_colors', 10)
        
        # Training configuration
        self.learning_rate = config.get('learning_rate', 1e-4)
        self.weight_decay = config.get('weight_decay', 1.0)
        self.epochs = config.get('epochs', 10)  # Fewer epochs for testing
        self.eval_interval = config.get('eval_interval', 2)
        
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
        
        # Initialize optimizer
        self.optimizer = AdamATan2(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(config.get('beta1', 0.9), config.get('beta2', 0.95))
        )
        
        # Training state
        self.step = 0
        self.epoch = 0
        
    def create_dummy_batch(self) -> Dict[str, torch.Tensor]:
        """Create a dummy batch for testing."""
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
        """Single training step."""
        self.model.train()
        
        # Initialize carry
        carry = self.model.initial_carry(batch)
        
        # Forward pass
        carry, loss, metrics, outputs, finished = self.loss_head(carry, batch)
        
        # Backward pass
        loss.backward()
        
        # Update optimizer
        self.optimizer.step()
        self.optimizer.zero_grad()
        
        self.step += 1
        
        return {
            'loss': loss.item(),
            'step': self.step,
            'lr': self.optimizer.param_groups[0]['lr']
        }
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on validation data."""
        self.model.eval()
        
        with torch.no_grad():
            # Create dummy validation batch
            val_batch = self.create_dummy_batch()
            
            # Initialize carry
            carry = self.model.initial_carry(val_batch)
            
            # Forward pass
            carry, loss, metrics, outputs, finished = self.loss_head(carry, val_batch)
        
        return {
            'val_loss': loss.item(),
            'memory_utilization': 0.0,  # Simplified
            'core_success_rate': 0.0    # Simplified
        }
    
    def train(self):
        """Main training loop."""
        print(f"Starting Simplified Enhanced HRM training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.epochs):
            self.epoch = epoch
            
            # Training
            train_metrics = self.train_step(self.create_dummy_batch())
            
            # Logging
            print(f"Epoch {epoch}/{self.epochs}: Loss = {train_metrics['loss']:.4f}, "
                  f"LR = {train_metrics['lr']:.2e}")
            
            # Evaluation
            if epoch % self.eval_interval == 0:
                val_metrics = self.evaluate()
                print(f"Validation: Loss = {val_metrics['val_loss']:.4f}")
            
            # Save checkpoint
            if epoch % 5 == 0:
                self.save_checkpoint(f"enhanced_hrm_simple_epoch_{epoch}.pt")
        
        print("Training completed!")
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'loss_head_state_dict': self.loss_head.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'step': self.step,
            'epoch': self.epoch
        }
        
        torch.save(checkpoint, filename)
        print(f"Checkpoint saved: {filename}")


def main():
    """Main training function."""
    # Configuration
    config = {
        'vocab_size': 1000,
        'hidden_dim': 256,  # Smaller for testing
        'num_layers': 2,    # Fewer layers for testing
        'num_heads': 4,
        'seq_len': 81,
        'batch_size': 2,
        'num_puzzle_identifiers': 100,
        'grid_size': 9,
        'num_colors': 10,
        'learning_rate': 1e-4,
        'weight_decay': 1.0,
        'beta1': 0.9,
        'beta2': 0.95,
        'epochs': 10,  # Fewer epochs for testing
        'eval_interval': 2
    }
    
    # Create trainer
    trainer = SimpleEnhancedHRMTrainer(config)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
