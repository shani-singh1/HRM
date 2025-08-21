#!/usr/bin/env python3
"""
Test script to verify CPU compatibility of HRM with our custom Adam-atan2 implementation.
"""

import torch
import sys
import os

# Add the current directory to the path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_adam_atan2():
    """Test our CPU-compatible Adam-atan2 implementation."""
    print("Testing CPU-compatible Adam-atan2...")
    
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
        
        print("✓ Adam-atan2 test passed!")
        return True
        
    except Exception as e:
        print(f"✗ Adam-atan2 test failed: {e}")
        return False

def test_device_detection():
    """Test device detection logic."""
    print("Testing device detection...")
    
    try:
        # Test device detection
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"✓ Detected device: {device}")
        
        # Test tensor creation on detected device
        tensor = torch.randn(5, 5, device=device)
        print(f"✓ Created tensor on {tensor.device}")
        
        return True
        
    except Exception as e:
        print(f"✗ Device detection test failed: {e}")
        return False

def test_attention_fallback():
    """Test attention fallback mechanism."""
    print("Testing attention fallback...")
    
    try:
        from models.layers import Attention, FLASH_ATTN_AVAILABLE
        
        print(f"FlashAttention available: {FLASH_ATTN_AVAILABLE}")
        
        # Create attention module
        attention = Attention(
            hidden_size=64,
            head_dim=8,
            num_heads=8,
            num_key_value_heads=8,
            causal=False
        )
        
        # Create dummy input
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, 64)
        
        # Create rotary embeddings
        from models.layers import RotaryEmbedding
        rotary_emb = RotaryEmbedding(dim=8, max_position_embeddings=seq_len, base=10000)
        cos_sin = rotary_emb()
        
        # Forward pass
        output = attention(cos_sin, hidden_states)
        
        print(f"✓ Attention test passed! Output shape: {output.shape}")
        return True
        
    except Exception as e:
        print(f"✗ Attention test failed: {e}")
        return False

def test_model_imports():
    """Test that all model components can be imported."""
    print("Testing model imports...")
    
    try:
        # Test imports
        from models.layers import Attention, SwiGLU, CastedLinear, CastedEmbedding
        from models.losses import ACTLossHead
        from models.sparse_embedding import CastedSparseEmbedding, CastedSparseEmbeddingSignSGD_Distributed
        from models.common import trunc_normal_init_
        
        print("✓ All model imports successful!")
        return True
        
    except Exception as e:
        print(f"✗ Model import test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Running CPU compatibility tests for HRM...")
    print("=" * 50)
    
    tests = [
        test_adam_atan2,
        test_device_detection,
        test_attention_fallback,
        test_model_imports,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! HRM should be CPU-compatible.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
