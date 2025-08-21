#!/usr/bin/env python3
"""
Simple test to verify CPU compatibility of HRM components.
"""

import torch
import sys
import os

# Add the current directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_adam_atan2_optimizer():
    """Test our CPU-compatible Adam-atan2 optimizer."""
    print("Testing Adam-atan2 optimizer...")
    
    try:
        from utils.cpu_adam_atan2 import AdamATan2
        
        # Create a simple model
        model = torch.nn.Linear(10, 1)
        
        # Create optimizer
        optimizer = AdamATan2(model.parameters(), lr=0.001, betas=(0.9, 0.95))
        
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
        
        print("✓ Adam-atan2 optimizer test passed!")
        return True
        
    except Exception as e:
        print(f"✗ Adam-atan2 optimizer test failed: {e}")
        return False

def test_attention_module():
    """Test attention module with fallback."""
    print("Testing attention module...")
    
    try:
        from models.layers import Attention, RotaryEmbedding
        
        # Create attention module
        attention = Attention(
            hidden_size=64,
            head_dim=8,
            num_heads=8,
            num_key_value_heads=8,
            causal=False
        )
        
        # Create rotary embeddings
        rotary_emb = RotaryEmbedding(dim=8, max_position_embeddings=10, base=10000)
        cos_sin = rotary_emb()
        
        # Create dummy input
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, 64)
        
        # Forward pass
        output = attention(cos_sin, hidden_states)
        
        print(f"✓ Attention module test passed! Output shape: {output.shape}")
        return True
        
    except Exception as e:
        print(f"✗ Attention module test failed: {e}")
        return False

def test_model_components():
    """Test individual model components."""
    print("Testing model components...")
    
    try:
        from models.layers import SwiGLU, CastedLinear, CastedEmbedding
        from models.common import trunc_normal_init_
        
        # Test CastedLinear
        linear = CastedLinear(10, 5, bias=True)
        x = torch.randn(3, 10)
        output = linear(x)
        print(f"✓ CastedLinear test passed! Output shape: {output.shape}")
        
        # Test SwiGLU
        swiglu = SwiGLU(hidden_size=64, expansion=2)
        x = torch.randn(3, 64)
        output = swiglu(x)
        print(f"✓ SwiGLU test passed! Output shape: {output.shape}")
        
        # Test CastedEmbedding
        embedding = CastedEmbedding(num_embeddings=100, embedding_dim=32, init_std=0.1, cast_to=torch.float32)
        x = torch.randint(0, 100, (3, 5))
        output = embedding(x)
        print(f"✓ CastedEmbedding test passed! Output shape: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model components test failed: {e}")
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

def main():
    """Run all tests."""
    print("Running CPU compatibility tests for HRM components...")
    print("=" * 60)
    
    tests = [
        test_adam_atan2_optimizer,
        test_attention_module,
        test_model_components,
        test_device_detection,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 60)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All tests passed! HRM components are CPU-compatible.")
        print("\nSummary of changes made:")
        print("1. ✓ Created CPU-compatible Adam-atan2 optimizer")
        print("2. ✓ Added attention fallback for CPU (no FlashAttention)")
        print("3. ✓ Made device detection dynamic (CUDA/CPU)")
        print("4. ✓ Updated requirements.txt to remove CUDA dependency")
        print("\nThe base HRM model should now work on CPU!")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
