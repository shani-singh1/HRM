import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict
import heapq


class KVMemory(nn.Module):
    """
    Persistent episodic KV memory with similarity-based retrieval.
    Stores discovered schemas, partial solutions, and transformation rules.
    """
    
    def __init__(self, key_dim: int, value_dim: int, max_memory_size: int = 1000, temperature: float = 0.1):
        super().__init__()
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.max_memory_size = max_memory_size
        self.temperature = temperature
        
        # Memory storage
        self.keys = nn.Parameter(torch.randn(max_memory_size, key_dim))
        self.values = nn.Parameter(torch.randn(max_memory_size, value_dim))
        self.metadata = nn.Parameter(torch.zeros(max_memory_size, 3))  # [usage_count, last_used, puzzle_id]
        
        # Initialize with small random values
        nn.init.normal_(self.keys, mean=0.0, std=0.1)
        nn.init.normal_(self.values, mean=0.0, std=0.1)
        
        # Memory management
        self.usage_count = torch.zeros(max_memory_size, device=self.keys.device)
        self.last_used = torch.zeros(max_memory_size, device=self.keys.device)
        self.puzzle_ids = torch.zeros(max_memory_size, device=self.keys.device, dtype=torch.long)
        self.memory_mask = torch.zeros(max_memory_size, device=self.keys.device, dtype=torch.bool)
        
        # Current memory size
        self.current_size = 0
        
        # Key and value encoders
        self.key_encoder = nn.Sequential(
            nn.Linear(key_dim, key_dim),
            nn.ReLU(),
            nn.Linear(key_dim, key_dim)
        )
        
        self.value_encoder = nn.Sequential(
            nn.Linear(value_dim, value_dim),
            nn.ReLU(),
            nn.Linear(value_dim, value_dim)
        )
        
    def compute_similarity(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between query and keys.
        
        Args:
            query: [batch_size, key_dim]
            keys: [num_keys, key_dim]
            
        Returns:
            similarity: [batch_size, num_keys]
        """
        # Normalize for cosine similarity
        query_norm = F.normalize(query, p=2, dim=-1)
        keys_norm = F.normalize(keys, p=2, dim=-1)
        
        # Compute cosine similarity
        similarity = torch.matmul(query_norm, keys_norm.transpose(-2, -1))
        
        return similarity
    
    def read(self, query: torch.Tensor, top_k: int = 5, puzzle_id: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retrieve top-k most similar memories.
        
        Args:
            query: [batch_size, key_dim] - query key
            top_k: number of memories to retrieve
            puzzle_id: optional puzzle ID for filtering
            
        Returns:
            retrieved_values: [batch_size, top_k, value_dim]
            retrieved_keys: [batch_size, top_k, key_dim]
            similarity_scores: [batch_size, top_k]
        """
        batch_size = query.shape[0]
        
        # Encode query
        encoded_query = self.key_encoder(query)
        
        # Get active memory entries
        if self.current_size == 0:
            # Return zeros if memory is empty
            retrieved_values = torch.zeros(batch_size, top_k, self.value_dim, device=query.device)
            retrieved_keys = torch.zeros(batch_size, top_k, self.key_dim, device=query.device)
            similarity_scores = torch.zeros(batch_size, top_k, device=query.device)
            return retrieved_values, retrieved_keys, similarity_scores
        
        active_mask = self.memory_mask[:self.current_size]
        active_keys = self.keys[:self.current_size][active_mask]
        active_values = self.values[:self.current_size][active_mask]
        
        if len(active_keys) == 0:
            # Return zeros if no active memories
            retrieved_values = torch.zeros(batch_size, top_k, self.value_dim, device=query.device)
            retrieved_keys = torch.zeros(batch_size, top_k, self.key_dim, device=query.device)
            similarity_scores = torch.zeros(batch_size, top_k, device=query.device)
            return retrieved_values, retrieved_keys, similarity_scores
        
        # Filter by puzzle_id if provided
        if puzzle_id is not None:
            active_puzzle_ids = self.puzzle_ids[:self.current_size][active_mask]
            # Handle both scalar and tensor puzzle_id
            if isinstance(puzzle_id, torch.Tensor):
                if puzzle_id.numel() == 1:
                    puzzle_id_scalar = puzzle_id.item()
                else:
                    # For batch processing, use the first element or skip filtering
                    puzzle_id_scalar = puzzle_id[0].item()
            else:
                puzzle_id_scalar = puzzle_id
            puzzle_mask = (active_puzzle_ids == puzzle_id_scalar)
            if puzzle_mask.sum() > 0:
                active_keys = active_keys[puzzle_mask]
                active_values = active_values[puzzle_mask]
            else:
                # If no memories for this puzzle, use all memories
                pass
        
        # Compute similarities
        similarities = self.compute_similarity(encoded_query, active_keys)  # [batch_size, num_active]
        
        # Get top-k for each batch item
        retrieved_values = []
        retrieved_keys = []
        similarity_scores = []
        
        for i in range(batch_size):
            # Get top-k indices
            if similarities[i].shape[0] <= top_k:
                top_indices = torch.arange(similarities[i].shape[0], device=query.device)
            else:
                top_scores, top_indices = torch.topk(similarities[i], k=min(top_k, similarities[i].shape[0]))
            
            # Retrieve values and keys
            batch_values = active_values[top_indices]
            batch_keys = active_keys[top_indices]
            batch_scores = similarities[i][top_indices]
            
            # Pad if necessary
            if len(batch_values) < top_k:
                padding_size = top_k - len(batch_values)
                batch_values = torch.cat([batch_values, torch.zeros(padding_size, self.value_dim, device=query.device)], dim=0)
                batch_keys = torch.cat([batch_keys, torch.zeros(padding_size, self.key_dim, device=query.device)], dim=0)
                batch_scores = torch.cat([batch_scores, torch.zeros(padding_size, device=query.device)], dim=0)
            
            retrieved_values.append(batch_values)
            retrieved_keys.append(batch_keys)
            similarity_scores.append(batch_scores)
        
        retrieved_values = torch.stack(retrieved_values, dim=0)
        retrieved_keys = torch.stack(retrieved_keys, dim=0)
        similarity_scores = torch.stack(similarity_scores, dim=0)
        
        # Update usage statistics
        if puzzle_id is not None:
            self._update_usage_stats(top_indices, puzzle_id)
        
        return retrieved_values, retrieved_keys, similarity_scores
    
    def write(self, key: torch.Tensor, value: torch.Tensor, puzzle_id: int, metadata: Optional[Dict] = None):
        """
        Write a new memory entry.
        
        Args:
            key: [batch_size, key_dim] - memory key
            value: [batch_size, value_dim] - memory value
            puzzle_id: puzzle identifier
            metadata: optional additional metadata
        """
        batch_size = key.shape[0]
        
        # Encode key and value
        encoded_key = self.key_encoder(key)
        encoded_value = self.value_encoder(value)
        
        for i in range(batch_size):
            # Check if we need to evict old memories
            if self.current_size >= self.max_memory_size:
                self._evict_least_used()
            
            # Add new memory - use non-inplace operations
            memory_idx = self.current_size
            with torch.no_grad():
                self.keys.data[memory_idx] = encoded_key[i].detach()
                self.values.data[memory_idx] = encoded_value[i].detach()
                self.puzzle_ids[memory_idx] = puzzle_id
                self.usage_count[memory_idx] = 1
                self.last_used[memory_idx] = 0  # Will be updated on next read
                self.memory_mask[memory_idx] = True
            
            self.current_size += 1
    
    def _evict_least_used(self):
        """Evict the least recently used memory entry."""
        if self.current_size == 0:
            return
        
        # Find least used entry
        active_mask = self.memory_mask[:self.current_size]
        active_usage = self.usage_count[:self.current_size][active_mask]
        active_last_used = self.last_used[:self.current_size][active_mask]
        
        # Combine usage count and recency
        eviction_score = active_usage + 0.1 * active_last_used  # Weight recency less than usage
        
        # Find least valuable entry
        min_idx = torch.argmin(eviction_score)
        
        # Convert back to global index
        global_indices = torch.arange(self.current_size, device=self.keys.device)
        global_min_idx = global_indices[active_mask][min_idx]
        
        # Evict by setting mask to False (use no_grad to avoid inplace issues)
        with torch.no_grad():
            self.memory_mask[global_min_idx] = False
            
            # Compact memory by moving last entry to evicted position
            if global_min_idx < self.current_size - 1:
                last_idx = self.current_size - 1
                self.keys.data[global_min_idx] = self.keys.data[last_idx].clone()
                self.values.data[global_min_idx] = self.values.data[last_idx].clone()
                self.puzzle_ids[global_min_idx] = self.puzzle_ids[last_idx]
                self.usage_count[global_min_idx] = self.usage_count[last_idx]
                self.last_used[global_min_idx] = self.last_used[last_idx]
                self.memory_mask[global_min_idx] = self.memory_mask[last_idx]
            
            self.current_size -= 1
    
    def _update_usage_stats(self, indices: torch.Tensor, puzzle_id: int):
        """Update usage statistics for accessed memories."""
        # Increment usage count and update last used time (use no_grad)
        with torch.no_grad():
            self.usage_count[indices] += 1
            self.last_used[indices] = 0  # Reset recency counter
        
        # Increment recency counter for all other memories (use no_grad)
        with torch.no_grad():
            other_mask = torch.ones(self.current_size, dtype=torch.bool, device=self.keys.device)
            other_mask[indices] = False
            self.last_used[:self.current_size][other_mask] += 1
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory usage statistics."""
        if self.current_size == 0:
            return {
                'current_size': 0,
                'max_size': self.max_memory_size,
                'utilization': 0.0,
                'avg_usage_count': 0.0,
                'unique_puzzles': 0
            }
        
        active_mask = self.memory_mask[:self.current_size]
        active_usage = self.usage_count[:self.current_size][active_mask]
        active_puzzle_ids = self.puzzle_ids[:self.current_size][active_mask]
        
        return {
            'current_size': self.current_size,
            'max_size': self.max_memory_size,
            'utilization': self.current_size / self.max_memory_size,
            'avg_usage_count': active_usage.float().mean().item(),
            'unique_puzzles': len(torch.unique(active_puzzle_ids))
        }
    
    def clear(self):
        """Clear all memories."""
        self.current_size = 0
        self.memory_mask.fill_(False)
        self.usage_count.fill_(0)
        self.last_used.fill_(0)
        self.puzzle_ids.fill_(0)


class MemoryRetriever(nn.Module):
    """
    Neural retriever that learns to query the KV memory effectively.
    """
    
    def __init__(self, input_dim: int, key_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.key_dim = key_dim
        self.hidden_dim = hidden_dim
        
        # Query encoder
        self.query_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, key_dim)
        )
        
        # Attention mechanism for combining retrieved memories
        self.memory_attention = nn.MultiheadAttention(
            embed_dim=key_dim,
            num_heads=4,
            batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Linear(key_dim, input_dim)
        
    def forward(self, input_features: torch.Tensor, memory: KVMemory, puzzle_id: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve and integrate memories with input features.
        
        Args:
            input_features: [batch_size, seq_len, input_dim]
            memory: KVMemory instance
            puzzle_id: optional puzzle ID for filtering
            
        Returns:
            enhanced_features: [batch_size, seq_len, input_dim]
            memory_weights: [batch_size, seq_len, top_k] - attention weights
        """
        batch_size, seq_len, _ = input_features.shape
        
        # Encode queries from input features
        queries = self.query_encoder(input_features)  # [batch_size, seq_len, key_dim]
        
        # Retrieve memories for each position
        all_retrieved_values = []
        all_memory_weights = []
        
        for i in range(seq_len):
            query = queries[:, i, :]  # [batch_size, key_dim]
            retrieved_values, _, similarity_scores = memory.read(query, top_k=5, puzzle_id=puzzle_id)
            
            # Apply attention to combine retrieved memories
            retrieved_values_flat = retrieved_values.view(batch_size * 5, -1)  # [batch_size * top_k, key_dim]
            query_expanded = query.unsqueeze(1).expand(-1, 5, -1).reshape(batch_size * 5, -1)  # [batch_size * top_k, key_dim]
            
            # Self-attention over retrieved memories
            attended_values, attention_weights = self.memory_attention(
                query_expanded.unsqueeze(1),  # [batch_size * top_k, 1, key_dim]
                retrieved_values_flat.unsqueeze(1),  # [batch_size * top_k, 1, key_dim]
                retrieved_values_flat.unsqueeze(1)   # [batch_size * top_k, 1, key_dim]
            )
            
            # Reshape back
            attended_values = attended_values.view(batch_size, 5, -1)  # [batch_size, top_k, key_dim]
            attention_weights = attention_weights.view(batch_size, 5)  # [batch_size, top_k]
            
            # Weighted sum of retrieved values
            memory_context = torch.sum(attended_values * attention_weights.unsqueeze(-1), dim=1)  # [batch_size, key_dim]
            
            all_retrieved_values.append(memory_context)
            all_memory_weights.append(attention_weights)
        
        # Stack across sequence length
        memory_contexts = torch.stack(all_retrieved_values, dim=1)  # [batch_size, seq_len, key_dim]
        memory_weights = torch.stack(all_memory_weights, dim=1)  # [batch_size, seq_len, top_k]
        
        # Project back to input dimension and add residual connection
        enhanced_features = input_features + self.output_proj(memory_contexts)
        
        return enhanced_features, memory_weights
