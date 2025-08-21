#!/usr/bin/env python3
"""
Simple training script to test the base HRM model with CPU compatibility.
"""

import os
import sys
import torch
import hydra
from omegaconf import DictConfig
import tempfile
import shutil

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# We'll import what we need directly

def create_test_config():
    """Create a minimal test configuration for HRM."""
    config = {
        'arch': {
            'name': 'hrm.hrm_act_v1@HierarchicalReasoningModel_ACTV1',
            'loss': {
                'name': 'losses@ACTLossHead',
                'loss_type': 'stablemax_cross_entropy'
            },
            'halt_exploration_prob': 0.1,
            'halt_max_steps': 4,  # Reduced for testing
            'H_cycles': 2,
            'L_cycles': 2,
            'H_layers': 2,  # Reduced for testing
            'L_layers': 2,  # Reduced for testing
            'hidden_size': 128,  # Reduced for testing
            'num_heads': 4,
            'expansion': 2,
            'puzzle_emb_ndim': 128,
            'pos_encodings': 'rope'
        },
        'data_path': 'data/test',  # We'll create dummy data
        'global_batch_size': 4,  # Small batch size for testing
        'epochs': 1,  # Just one epoch for testing
        'eval_interval': 100,
        'checkpoint_every_eval': False,
        'test_set_mode': False,
        'epochs_per_iter': 1,
        'lr': 1e-4,
        'lr_min_ratio': 1.0,
        'lr_warmup_steps': 10,
        'beta1': 0.9,
        'beta2': 0.95,
        'weight_decay': 0.1,
        'puzzle_emb_weight_decay': 0.1,
        'puzzle_emb_lr': 1e-2,
        'seed': 42,
        'project_name': 'hrm_cpu_test',
        'run_name': 'test_run'
    }
    return config

def create_dummy_data():
    """Create dummy data for testing."""
    import numpy as np
    import json
    
    # Create test data directory
    data_dir = "data/test"
    os.makedirs(data_dir, exist_ok=True)
    
    # Create dummy ARC-style data
    # Simple 3x3 grids with random colors
    num_examples = 10
    grid_size = 3
    vocab_size = 5
    
    for split in ['train', 'val']:
        split_dir = os.path.join(data_dir, split)
        os.makedirs(split_dir, exist_ok=True)
        
        # Create metadata
        metadata = {
            "sets": ["test_set"],
            "vocab_size": vocab_size,
            "seq_len": grid_size * grid_size,
            "num_puzzle_identifiers": num_examples,
            "pad_id": 0,
            "ignore_label_id": -100,
            "blank_identifier_id": 0,
            "total_groups": 1,
            "mean_puzzle_examples": num_examples
        }
        
        with open(os.path.join(split_dir, "dataset.json"), "w") as f:
            json.dump(metadata, f)
        
        # Create dummy data arrays
        # Flatten grids to sequences
        inputs = []
        labels = []
        puzzle_identifiers = []
        puzzle_indices = [0]
        group_indices = [0]
        
        for i in range(num_examples):
            # Create input and output grids
            input_grid = np.random.randint(0, vocab_size, size=(grid_size, grid_size))
            output_grid = np.random.randint(0, vocab_size, size=(grid_size, grid_size))
            
            # Flatten to sequences
            input_seq = input_grid.flatten()
            output_seq = output_grid.flatten()
            
            inputs.append(input_seq)
            labels.append(output_seq)
            puzzle_identifiers.append(i)
            puzzle_indices.append(puzzle_indices[-1] + len(input_seq))
        
        group_indices.append(len(inputs))
        
        # Convert to numpy arrays
        inputs = np.array(inputs, dtype=np.int32)
        labels = np.array(labels, dtype=np.int32)
        puzzle_identifiers = np.array(puzzle_identifiers, dtype=np.int32)
        puzzle_indices = np.array(puzzle_indices, dtype=np.int32)
        group_indices = np.array(group_indices, dtype=np.int32)
        
        # Save arrays
        np.save(os.path.join(split_dir, "test_set__inputs.npy"), inputs)
        np.save(os.path.join(split_dir, "test_set__labels.npy"), labels)
        np.save(os.path.join(split_dir, "test_set__puzzle_identifiers.npy"), puzzle_identifiers)
        np.save(os.path.join(split_dir, "test_set__puzzle_indices.npy"), puzzle_indices)
        np.save(os.path.join(split_dir, "test_set__group_indices.npy"), group_indices)
    
    print(f"Created dummy data in {data_dir}")

def test_base_hrm():
    """Test the base HRM model with our CPU modifications."""
    print("Testing base HRM model...")
    
    try:
        # Create dummy data
        create_dummy_data()
        
        # Create test configuration
        config = create_test_config()
        
        # Set environment variables for CPU testing
        os.environ['DISABLE_COMPILE'] = '1'  # Disable torch.compile for CPU
        
        # Create a temporary directory for outputs
        with tempfile.TemporaryDirectory() as temp_dir:
            config['checkpoint_path'] = temp_dir
            
            # Convert config to DictConfig
            from omegaconf import OmegaConf
            cfg = OmegaConf.create(config)
            
            # Test model creation
            from pretrain import create_model, create_dataloader
            from puzzle_dataset import PuzzleDataset, PuzzleDatasetConfig
            
            # Create dataset
            dataset_config = PuzzleDatasetConfig(
                seed=42,
                dataset_path=config['data_path'],
                global_batch_size=config['global_batch_size'],
                test_set_mode=config['test_set_mode'],
                epochs_per_iter=config['epochs_per_iter'],
                rank=0,
                num_replicas=1
            )
            dataset = PuzzleDataset(dataset_config, split='train')
            
            # Create model
            model, optimizers, optimizer_lrs = create_model(cfg, dataset.metadata, world_size=1)
            
            print(f"✓ Model created successfully!")
            print(f"  - Model device: {next(model.parameters()).device}")
            print(f"  - Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            
            # Test a single forward pass
            dataloader, metadata = create_dataloader(cfg, 'train', rank=0, world_size=1)
            
            for batch in dataloader:
                # Move batch to device
                device = next(model.parameters()).device
                batch = {k: v.to(device) for k, v in batch.items()}
                
                # Initialize carry
                carry = model.initial_carry(batch)
                
                # Forward pass
                carry, loss, metrics, _, _ = model(carry=carry, batch=batch, return_keys=[])
                
                print(f"✓ Forward pass successful!")
                print(f"  - Loss: {loss.item():.4f}")
                print(f"  - Metrics: {metrics}")
                break
            
            return True
            
    except Exception as e:
        print(f"✗ Base HRM test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    print("Testing base HRM with CPU compatibility...")
    print("=" * 60)
    
    if test_base_hrm():
        print("\n🎉 Base HRM test passed! The model is ready for training.")
        print("\nNext steps:")
        print("1. Prepare your ARC dataset")
        print("2. Update the data_path in config/cfg_pretrain.yaml")
        print("3. Run training with: python pretrain.py")
        return True
    else:
        print("\n❌ Base HRM test failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
