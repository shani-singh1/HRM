import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from typing import Tuple, Optional


class SlotAttention(nn.Module):
    """
    Slot Attention module for extracting object representations from visual input.
    Based on the Slot Attention paper: https://arxiv.org/abs/2006.15055
    """
    
    def __init__(self, num_slots: int, slot_dim: int, hidden_dim: int, num_iterations: int = 3):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.hidden_dim = hidden_dim
        self.num_iterations = num_iterations
        
        # Learnable slot embeddings
        self.slot_embeddings = nn.Parameter(torch.randn(1, num_slots, slot_dim))
        nn.init.xavier_uniform_(self.slot_embeddings)
        
        # Attention components
        self.norm_inputs = nn.LayerNorm(hidden_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_mlp = nn.LayerNorm(slot_dim)
        
        # Projections
        self.project_q = nn.Linear(slot_dim, hidden_dim, bias=False)
        self.project_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.project_v = nn.Linear(hidden_dim, slot_dim, bias=False)
        
        # MLP for slot updates
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, slot_dim)
        )
        
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: [batch_size, num_inputs, hidden_dim] - flattened grid features
            
        Returns:
            slots: [batch_size, num_slots, slot_dim] - object representations
        """
        batch_size, num_inputs, hidden_dim = inputs.shape
        
        # Initialize slots
        slots = self.slot_embeddings.expand(batch_size, -1, -1)
        
        # Normalize inputs
        inputs = self.norm_inputs(inputs)
        
        # Iterative refinement
        for _ in range(self.num_iterations):
            slots_prev = slots
            slots = self.norm_slots(slots)
            
            # Compute attention
            q = self.project_q(slots)  # [batch_size, num_slots, hidden_dim]
            k = self.project_k(inputs)  # [batch_size, num_inputs, hidden_dim]
            v = self.project_v(inputs)  # [batch_size, num_inputs, hidden_dim]
            
            # Scaled dot-product attention
            scale = hidden_dim ** -0.5
            attn_logits = scale * torch.einsum('bsi,bni->bsn', q, k)
            attn_weights = F.softmax(attn_logits, dim=-1)
            
            # Weighted sum of values
            updates = torch.einsum('bsn,bni->bsi', attn_weights, v)
            
            # Update slots
            slots = slots_prev + updates
            slots = slots + self.mlp(self.norm_mlp(slots))
            
        return slots


class GridToSlots(nn.Module):
    """
    Converts 2D grids to object slots using CNN + Slot Attention.
    """
    
    def __init__(self, grid_size: int, num_colors: int, num_slots: int, slot_dim: int, hidden_dim: int):
        super().__init__()
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        
        # CNN to extract features from grid
        self.cnn = nn.Sequential(
            nn.Conv2d(num_colors, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, grid_size * grid_size, hidden_dim))
        
        # Slot attention
        self.slot_attention = SlotAttention(num_slots, slot_dim, hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(slot_dim, slot_dim)
        
    def forward(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            
        Returns:
            slots: [batch_size, num_slots, slot_dim] - object representations
            slot_masks: [batch_size, num_slots, grid_size, grid_size] - attention masks
        """
        batch_size = grid.shape[0]
        
        # One-hot encode colors
        grid_onehot = F.one_hot(grid.long(), num_classes=self.num_colors).float()
        grid_onehot = grid_onehot.permute(0, 3, 1, 2)  # [batch_size, num_colors, grid_size, grid_size]
        
        # Extract features with CNN
        features = self.cnn(grid_onehot)  # [batch_size, hidden_dim, grid_size, grid_size]
        
        # Flatten spatial dimensions
        features = einops.rearrange(features, 'b c h w -> b (h w) c')
        
        # Add positional encoding
        features = features + self.pos_encoding
        
        # Apply slot attention
        slots = self.slot_attention(features)
        slots = self.output_proj(slots)
        
        # Generate slot masks (attention weights from last iteration)
        with torch.no_grad():
            # Recompute attention for mask generation
            features_norm = self.slot_attention.norm_inputs(features)
            slots_norm = self.slot_attention.norm_slots(slots)
            
            q = self.slot_attention.project_q(slots_norm)
            k = self.slot_attention.project_k(features_norm)
            
            scale = self.slot_attention.hidden_dim ** -0.5
            attn_logits = scale * torch.einsum('bsi,bni->bsn', q, k)
            attn_weights = F.softmax(attn_logits, dim=-1)
            
            # Reshape to spatial dimensions
            slot_masks = einops.rearrange(attn_weights, 'b s (h w) -> b s h w', h=self.grid_size, w=self.grid_size)
        
        return slots, slot_masks


class SlotEncoder(nn.Module):
    """
    Main slot encoder that extracts object representations from grids.
    """
    
    def __init__(self, grid_size: int, num_colors: int, num_slots: int = 8, slot_dim: int = 64):
        super().__init__()
        self.grid_to_slots = GridToSlots(grid_size, num_colors, num_slots, slot_dim, hidden_dim=128)
        
    def forward(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            
        Returns:
            slots: [batch_size, num_slots, slot_dim] - object representations
            slot_masks: [batch_size, num_slots, grid_size, grid_size] - attention masks
        """
        return self.grid_to_slots(grid)
