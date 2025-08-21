#!/usr/bin/env python3
"""
Comprehensive test script for Enhanced HRM to verify all components work correctly.
"""

import os
import sys
import torch
import numpy as np
from typing import Dict, Any

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_cpu_compatibility():
    """Test CPU-compatible Adam-atan2 optimizer."""
    print("🔧 Testing CPU Adam-atan2 optimizer...")
    
    try:
        from utils.cpu_adam_atan2 import AdamATan2
        
        # Create a simple model
        model = torch.nn.Linear(10, 1)
        
        # Create optimizer
        optimizer = AdamATan2(model.parameters(), lr=0.001)
        
        # Create dummy data
        x = torch.randn(5, 10)
        y = torch.randn(5, 1)
        
        # Forward pass
        output = model(x)
        loss = torch.nn.functional.mse_loss(output, y)
        
        # Backward pass
        loss.backward()
        
        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()
        
        print("✅ CPU Adam-atan2 optimizer works correctly!")
        return True
        
    except Exception as e:
        print(f"❌ CPU Adam-atan2 optimizer failed: {e}")
        return False

def test_slot_encoder():
    """Test slot encoder and graph network."""
    print("🎯 Testing Slot Encoder and Graph Network...")
    
    try:
        from models.perception.slot_encoder import SlotEncoder
        from models.perception.graph_builder import SlotGraphNetwork
        
        # Create slot encoder
        slot_encoder = SlotEncoder(grid_size=9, num_colors=10, num_slots=8, slot_dim=64)
        
        # Create dummy grid
        batch_size = 2
        grid = torch.randint(0, 10, (batch_size, 9, 9))
        
        # Extract slots
        slots, slot_masks = slot_encoder(grid)
        
        # Verify shapes
        assert slots.shape == (batch_size, 8, 64), f"Expected slots shape (2, 8, 64), got {slots.shape}"
        assert slot_masks.shape == (batch_size, 8, 9, 9), f"Expected slot_masks shape (2, 8, 9, 9), got {slot_masks.shape}"
        
        # Test graph network
        graph_network = SlotGraphNetwork(slot_dim=64, num_layers=2)
        updated_slots, adjacency, edge_features = graph_network(slots, slot_masks)
        
        # Verify shapes
        assert updated_slots.shape == (batch_size, 8, 64), f"Expected updated_slots shape (2, 8, 64), got {updated_slots.shape}"
        assert adjacency.shape == (batch_size, 8, 8), f"Expected adjacency shape (2, 8, 8), got {adjacency.shape}"
        
        print("✅ Slot Encoder and Graph Network work correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Slot Encoder and Graph Network failed: {e}")
        return False

def test_memory_system():
    """Test KV memory and retriever."""
    print("🧠 Testing Memory System...")
    
    try:
        from models.memory.kv_tape import KVMemory, MemoryRetriever
        
        # Create memory system
        memory = KVMemory(key_dim=64, value_dim=64, max_memory_size=100)
        retriever = MemoryRetriever(input_dim=128, key_dim=64)
        
        # Test write
        batch_size = 2
        key = torch.randn(batch_size, 64)
        value = torch.randn(batch_size, 64)
        memory.write(key, value, puzzle_id=1)
        
        # Test read
        query = torch.randn(batch_size, 64)
        retrieved_values, retrieved_keys, similarity_scores = memory.read(query, top_k=3)
        
        # Verify shapes
        assert retrieved_values.shape == (batch_size, 3, 64), f"Expected retrieved_values shape (2, 3, 64), got {retrieved_values.shape}"
        assert retrieved_keys.shape == (batch_size, 3, 64), f"Expected retrieved_keys shape (2, 3, 64), got {retrieved_keys.shape}"
        assert similarity_scores.shape == (batch_size, 3), f"Expected similarity_scores shape (2, 3), got {similarity_scores.shape}"
        
        # Test retriever
        input_features = torch.randn(batch_size, 10, 128)
        enhanced_features, memory_weights = retriever(input_features, memory)
        
        # Verify shapes
        assert enhanced_features.shape == (batch_size, 10, 128), f"Expected enhanced_features shape (2, 10, 128), got {enhanced_features.shape}"
        assert memory_weights.shape == (batch_size, 10, 5), f"Expected memory_weights shape (2, 10, 5), got {memory_weights.shape}"
        
        print("✅ Memory System works correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Memory System failed: {e}")
        return False

def test_constraint_propagator():
    """Test constraint propagator."""
    print("🧩 Testing Constraint Propagator...")
    
    try:
        from models.cores.constraint_propagator import SudokuConstraintPropagator
        
        # Create constraint propagator
        propagator = SudokuConstraintPropagator(grid_size=9)
        
        # Create dummy Sudoku grid (ensure valid range)
        batch_size = 2
        grid = torch.randint(0, 9, (batch_size, 9, 9))  # Values 0-8 for 9x9 Sudoku
        
        # Apply constraint propagation
        result = propagator(grid, num_iterations=2)
        
        # Verify output structure
        assert 'updated_grid' in result, "Missing 'updated_grid' in result"
        assert 'violations' in result, "Missing 'violations' in result"
        assert 'constraint_satisfaction' in result, "Missing 'constraint_satisfaction' in result"
        assert 'sudoku_validity' in result, "Missing 'sudoku_validity' in result"
        
        # Verify shapes
        updated_grid = result['updated_grid']
        assert updated_grid.shape == (batch_size, 9, 9, 9), f"Expected updated_grid shape (2, 9, 9, 9), got {updated_grid.shape}"
        
        print("✅ Constraint Propagator works correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Constraint Propagator failed: {e}")
        return False

def test_meta_orchestrator():
    """Test meta-orchestrator."""
    print("🎼 Testing Meta-Orchestrator...")
    
    try:
        from models.meta_orchestrator import AdaptiveMetaOrchestrator
        from models.cores.constraint_propagator import SudokuConstraintPropagator
        
        # Create core configs
        core_configs = {
            'constraint_propagator': {
                'output_dim': 9 * 9 * 9,
                'type': 'sudoku'
            }
        }
        
        # Create meta-orchestrator
        orchestrator = AdaptiveMetaOrchestrator(input_dim=128, core_configs=core_configs)
        
        # Register constraint propagator
        propagator = SudokuConstraintPropagator(grid_size=9)
        orchestrator.register_core('constraint_propagator', propagator)
        
        # Test core selection
        batch_size = 2
        features = torch.randn(batch_size, 128)
        core_probs, cost_estimates = orchestrator.select_core(features)
        
        # Verify shapes
        assert core_probs.shape == (batch_size, 1), f"Expected core_probs shape (2, 1), got {core_probs.shape}"
        assert cost_estimates.shape == (batch_size, 1), f"Expected cost_estimates shape (2, 1), got {cost_estimates.shape}"
        
        # Test core execution
        inputs = {'grid': torch.randint(0, 9, (batch_size, 9, 9)), 'num_iterations': 2}
        result = orchestrator(features, inputs, use_all_cores=True)
        
        # Verify output structure
        assert 'core_outputs' in result, "Missing 'core_outputs' in result"
        assert 'core_probs' in result, "Missing 'core_probs' in result"
        assert 'integrated_output' in result, "Missing 'integrated_output' in result"
        
        print("✅ Meta-Orchestrator works correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Meta-Orchestrator failed: {e}")
        return False

def test_verifier_system():
    """Test verifier system."""
    print("✅ Testing Verifier System...")
    
    try:
        from models.verifier.verifier import create_default_verifier_registry
        
        # Create verifier registry
        registry = create_default_verifier_registry()
        
        # Test Sudoku verification
        batch_size = 2
        sudoku_grid = torch.randint(0, 9, (batch_size, 9, 9))  # Values 0-8 (0 = empty)
        result = registry.verify(sudoku_grid, task_type="sudoku")
        
        # Verify output structure
        assert 'ok' in result, "Missing 'ok' in result"
        assert 'is_complete' in result, "Missing 'is_complete' in result"
        assert 'constraint_satisfaction' in result, "Missing 'constraint_satisfaction' in result"
        
        # Verify shapes
        assert result['ok'].shape == (batch_size,), f"Expected ok shape (2,), got {result['ok'].shape}"
        assert result['is_complete'].shape == (batch_size,), f"Expected is_complete shape (2,), got {result['is_complete'].shape}"
        
        print("✅ Verifier System works correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Verifier System failed: {e}")
        return False

def test_enhanced_hrm_model():
    """Test the complete Enhanced HRM model."""
    print("🏗️ Testing Enhanced HRM Model...")
    
    try:
        from models.hrm.hrm_enhanced_v1 import EnhancedHierarchicalReasoningModel, EnhancedACTLossHead
        
        # Create model configuration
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
            'causal': False
        }
        
        # Create model
        model = EnhancedHierarchicalReasoningModel(**config)
        loss_head = EnhancedACTLossHead(model)
        
        # Create dummy batch
        batch_size = 2
        batch = {
            'input_ids': torch.randint(0, config['vocab_size'], (batch_size, config['seq_len'])),
            'labels': torch.randint(0, config['vocab_size'], (batch_size, config['seq_len'])),
            'grid_input': torch.randint(0, 9, (batch_size, config['grid_size'], config['grid_size'])),  # Valid range
            'puzzle_ids': torch.randint(0, config['num_puzzle_identifiers'], (batch_size,))
        }
        
        # Initialize carry
        carry = model.initial_carry(batch)
        
        # Forward pass
        carry, loss, metrics, outputs, finished = loss_head(carry, batch)
        
        # Verify outputs
        assert isinstance(loss, torch.Tensor), f"Expected loss to be tensor, got {type(loss)}"
        assert loss.dim() == 0, f"Expected scalar loss, got shape {loss.shape}"
        assert isinstance(metrics, dict), f"Expected metrics to be dict, got {type(metrics)}"
        assert 'loss' in metrics, "Missing 'loss' in metrics"
        assert 'count' in metrics, "Missing 'count' in metrics"
        
        print("✅ Enhanced HRM Model works correctly!")
        print(f"   📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"   📉 Loss value: {loss.item():.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Enhanced HRM Model failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_step():
    """Test a complete training step."""
    print("🏃 Testing Training Step...")
    
    try:
        from train_enhanced_hrm import EnhancedHRMTrainer
        
        # Create minimal config for testing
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
            'puzzle_emb_weight_decay': 1.0,
            'beta1': 0.9,
            'beta2': 0.95,
            'epochs': 1,  # Just one epoch for testing
            'eval_interval': 1
        }
        
        # Create trainer
        trainer = EnhancedHRMTrainer(config)
        
        # Test training step
        train_metrics = trainer.train_step(trainer.create_dummy_batch())
        
        # Verify metrics
        assert 'loss' in train_metrics, "Missing 'loss' in train_metrics"
        assert 'step' in train_metrics, "Missing 'step' in train_metrics"
        assert 'lr' in train_metrics, "Missing 'lr' in train_metrics"
        
        # Test evaluation
        val_metrics = trainer.evaluate()
        
        # Verify evaluation metrics
        assert 'val_loss' in val_metrics, "Missing 'val_loss' in val_metrics"
        assert 'memory_utilization' in val_metrics, "Missing 'memory_utilization' in val_metrics"
        
        print("✅ Training Step works correctly!")
        print(f"   📉 Training loss: {train_metrics['loss']:.4f}")
        print(f"   📊 Validation loss: {val_metrics['val_loss']:.4f}")
        print(f"   🧠 Memory utilization: {val_metrics['memory_utilization']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Training Step failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run comprehensive tests."""
    print("🧪 Enhanced HRM Comprehensive Test Suite")
    print("=" * 50)
    
    tests = [
        ("CPU Compatibility", test_cpu_compatibility),
        ("Slot Encoder & Graph Network", test_slot_encoder),
        ("Memory System", test_memory_system),
        ("Constraint Propagator", test_constraint_propagator),
        ("Meta-Orchestrator", test_meta_orchestrator),
        ("Verifier System", test_verifier_system),
        ("Enhanced HRM Model", test_enhanced_hrm_model),
        ("Training Step", test_training_step),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("🧪 Test Results Summary")
    print("=" * 50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print("=" * 50)
    print(f"📊 Overall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! Enhanced HRM is ready for training.")
    else:
        print("⚠️  Some tests failed. Please fix the issues before proceeding.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
