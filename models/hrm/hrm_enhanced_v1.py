import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
import einops

from models.perception.slot_encoder import SlotEncoder
from models.perception.graph_builder import SlotGraphNetwork
from models.memory.kv_tape import KVMemory, MemoryRetriever
from models.cores.constraint_propagator import SudokuConstraintPropagator
from models.meta_orchestrator import AdaptiveMetaOrchestrator
from models.verifier.verifier import create_default_verifier_registry
from models.layers import Attention
from models.sparse_embedding import CastedSparseEmbedding, CastedSparseEmbeddingSignSGD_Distributed


class MLP(nn.Module):
    """
    Simple MLP implementation.
    """
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class EnhancedInputNetwork(nn.Module):
    """
    Enhanced input network that combines token embeddings with object-centric representations.
    """
    
    def __init__(self, vocab_size: int, hidden_dim: int, grid_size: int = 9, num_colors: int = 10, 
                 num_slots: int = 8, slot_dim: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        
        # Original token embedding
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        
        # Slot encoder for object-centric representation
        self.slot_encoder = SlotEncoder(grid_size, num_colors, num_slots, slot_dim)
        
        # Graph network for relational reasoning
        self.graph_network = SlotGraphNetwork(slot_dim, num_layers=3)
        
        # Projection from slots to hidden dimension
        self.slot_projection = nn.Linear(slot_dim, hidden_dim)
        
        # Integration network
        self.integration_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # token + slot features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, input_ids: torch.Tensor, grid_input: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass combining token and object-centric representations.
        
        Args:
            input_ids: [batch_size, seq_len] - token IDs
            grid_input: [batch_size, grid_size, grid_size] - optional grid input
            
        Returns:
            enhanced_features: [batch_size, seq_len, hidden_dim] - enhanced features
        """
        batch_size, seq_len = input_ids.shape
        
        # Token embeddings
        token_features = self.token_embedding(input_ids)  # [batch_size, seq_len, hidden_dim]
        
        if grid_input is not None:
            # Extract object slots
            slots, slot_masks = self.slot_encoder(grid_input)  # [batch_size, num_slots, slot_dim]
            
            # Apply graph network for relational reasoning
            updated_slots, adjacency, edge_features = self.graph_network(slots, slot_masks)
            
            # Project slots to hidden dimension
            slot_features = self.slot_projection(updated_slots)  # [batch_size, num_slots, hidden_dim]
            
            # Pool slot features across sequence length
            # For now, we'll use mean pooling, but this could be more sophisticated
            pooled_slots = torch.mean(slot_features, dim=1, keepdim=True)  # [batch_size, 1, hidden_dim]
            pooled_slots = pooled_slots.expand(-1, seq_len, -1)  # [batch_size, seq_len, hidden_dim]
            
            # Integrate token and slot features
            combined_features = torch.cat([token_features, pooled_slots], dim=-1)
            enhanced_features = self.integration_net(combined_features)
        else:
            # Fallback to token-only features
            enhanced_features = token_features
        
        return enhanced_features


class EnhancedHRMBlock(nn.Module):
    """
    Enhanced HRM block with memory integration and core orchestration.
    """
    
    def __init__(self, hidden_dim: int, num_heads: int, memory_dim: int = 64, 
                 core_configs: Optional[Dict] = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.memory_dim = memory_dim
        
        # Memory system
        self.memory = KVMemory(memory_dim, memory_dim, max_memory_size=1000)
        self.memory_retriever = MemoryRetriever(hidden_dim, memory_dim)
        
        # Memory projection layers
        self.memory_key_proj = nn.Linear(hidden_dim, memory_dim)
        self.memory_value_proj = nn.Linear(hidden_dim, memory_dim)
        
        # Core orchestration
        if core_configs is not None:
            self.meta_orchestrator = AdaptiveMetaOrchestrator(hidden_dim, core_configs)
        else:
            self.meta_orchestrator = None
        
        # Attention layers
        head_dim = hidden_dim // num_heads
        self.attention = Attention(hidden_dim, head_dim, num_heads, num_heads, causal=False)
        self.attention_norm = nn.LayerNorm(hidden_dim)
        
        # MLP
        self.mlp = MLP(hidden_dim, hidden_dim * 4)
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        
        # Memory integration
        self.memory_integration = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # original + memory features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, x: torch.Tensor, puzzle_id: Optional[int] = None, 
                core_inputs: Optional[Dict] = None) -> torch.Tensor:
        """
        Forward pass with memory and core integration.
        
        Args:
            x: [batch_size, seq_len, hidden_dim] - input features
            puzzle_id: optional puzzle ID for memory retrieval
            core_inputs: optional inputs for algorithmic cores
            
        Returns:
            output: [batch_size, seq_len, hidden_dim] - enhanced features
        """
        batch_size, seq_len, _ = x.shape
        
        # Retrieve memories
        memory_enhanced, memory_weights = self.memory_retriever(x, self.memory, puzzle_id)
        
        # Apply attention (without RoPE for simplicity)
        attended = self.attention(None, x)
        attended = self.attention_norm(attended + x)
        
        # Apply MLP
        mlp_out = self.mlp(attended)
        mlp_out = self.mlp_norm(mlp_out + attended)
        
        # Integrate memory
        memory_integrated = self.memory_integration(torch.cat([mlp_out, memory_enhanced], dim=-1))
        
        # Apply core orchestration if available
        if self.meta_orchestrator is not None and core_inputs is not None:
            # Extract features for core selection
            core_features = torch.mean(memory_integrated, dim=1)  # [batch_size, hidden_dim]
            
            # Execute cores
            core_output = self.meta_orchestrator(core_features, core_inputs)
            
            # Integrate core outputs
            core_enhanced = core_output['integrated_output'].unsqueeze(1).expand(-1, seq_len, -1)
            final_output = memory_integrated + core_enhanced
        else:
            final_output = memory_integrated
        
        return final_output


class EnhancedHierarchicalReasoningModel(nn.Module):
    """
    Enhanced HRM with all improvements integrated.
    """
    
    def __init__(self, vocab_size: int, hidden_dim: int, num_layers: int, num_heads: int,
                 seq_len: int, batch_size: int, num_puzzle_identifiers: int, grid_size: int = 9,
                 num_colors: int = 10, causal: bool = False):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_puzzle_identifiers = num_puzzle_identifiers
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.causal = causal
        
        # Enhanced input network
        self.input_network = EnhancedInputNetwork(
            vocab_size, hidden_dim, grid_size, num_colors
        )
        
        # Puzzle embeddings
        self.puzzle_emb = CastedSparseEmbedding(
            num_puzzle_identifiers, hidden_dim, batch_size, 
            init_std=0.02, cast_to=torch.float32
        )
        
        # Enhanced HRM blocks
        core_configs = {
            'constraint_propagator': {
                'output_dim': grid_size * grid_size * grid_size,  # SudokuConstraintPropagator uses grid_size as num_colors
                'type': 'sudoku'
            }
        }
        
        self.h_blocks = nn.ModuleList([
            EnhancedHRMBlock(hidden_dim, num_heads, core_configs=core_configs)
            for _ in range(num_layers)
        ])
        
        self.l_blocks = nn.ModuleList([
            EnhancedHRMBlock(hidden_dim, num_heads, core_configs=core_configs)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
        
        # Verifier system
        self.verifier_registry = create_default_verifier_registry()
        
        # Register cores with meta-orchestrator
        self._register_cores()
        
    def _register_cores(self):
        """Register algorithmic cores with the meta-orchestrator."""
        # Create constraint propagator
        constraint_propagator = SudokuConstraintPropagator(grid_size=self.grid_size)
        
        # Register with each block's meta-orchestrator
        for block in self.h_blocks + self.l_blocks:
            if hasattr(block, 'meta_orchestrator') and block.meta_orchestrator is not None:
                block.meta_orchestrator.register_core('constraint_propagator', constraint_propagator)
    
    def initial_carry(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Initialize carry state.
        
        Args:
            batch: batch dictionary
            
        Returns:
            carry: carry state dictionary
        """
        batch_size = batch['inputs'].shape[0]
        
        # Initialize puzzle embeddings
        puzzle_ids = batch.get('puzzle_identifiers', torch.zeros(batch_size, dtype=torch.long))
        # Safety check: ensure puzzle IDs are within bounds
        puzzle_ids = puzzle_ids % self.num_puzzle_identifiers
        puzzle_emb = self.puzzle_emb(puzzle_ids)
        
        # Initialize memory state
        memory_state = {
            'puzzle_id': puzzle_ids,
            'step_count': torch.zeros(batch_size, dtype=torch.long),
            'core_usage': {}
        }
        
        return {
            'puzzle_emb': puzzle_emb,
            'memory_state': memory_state,
            'h_state': torch.zeros(batch_size, self.hidden_dim),
            'l_state': torch.zeros(batch_size, self.hidden_dim)
        }
    
    def forward(self, carry: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], 
                return_keys: List[str] = []) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, 
                                                     Dict[str, torch.Tensor], Dict[str, torch.Tensor], bool]:
        """
        Forward pass with enhanced features.
        
        Args:
            carry: carry state
            batch: batch dictionary
            return_keys: keys to return
            
        Returns:
            carry: updated carry state
            loss: loss value
            metrics: metrics dictionary
            outputs: output dictionary
            finished: whether computation is finished
        """
        batch_size = batch['inputs'].shape[0]
        
        # Extract inputs
        input_ids = batch['inputs']
        labels = batch.get('labels', input_ids)
        grid_input = batch.get('grid_input', None)
        puzzle_ids = carry['memory_state']['puzzle_id']
        
        # Enhanced input processing
        enhanced_features = self.input_network(input_ids, grid_input)
        
        # Add puzzle embeddings
        puzzle_emb = carry['puzzle_emb']
        enhanced_features = enhanced_features + puzzle_emb.unsqueeze(1)
        
        # Prepare core inputs if grid is available
        core_inputs = None
        if grid_input is not None:
            core_inputs = {
                'grid': grid_input,
                'num_iterations': 3
            }
        
        # H-module processing (slow, abstract)
        h_state = carry['h_state']
        for h_block in self.h_blocks:
            h_state = h_block(h_state.unsqueeze(1), puzzle_ids, core_inputs).squeeze(1)
        
        # L-module processing (fast, local)
        l_state = carry['l_state']
        for l_block in self.l_blocks:
            l_state = l_block(l_state.unsqueeze(1), puzzle_ids, core_inputs).squeeze(1)
        
        # Combine H and L states
        combined_state = h_state + l_state
        
        # Output projection
        logits = self.output_proj(combined_state.unsqueeze(1))  # [batch_size, 1, vocab_size]
        
        # Compute loss - match shapes properly
        # logits: [batch_size, 1, vocab_size], labels: [batch_size, seq_len]
        # For single token prediction, take the first token of labels
        target_labels = labels[:, 0]  # [batch_size]
        loss = F.cross_entropy(logits.squeeze(1), target_labels, ignore_index=-100)
        
        # Update carry
        carry['h_state'] = h_state
        carry['l_state'] = l_state
        carry['memory_state']['step_count'] += 1
        
        # Store outputs for memory
        if grid_input is not None:
            # Store grid state in memory
            grid_key_hidden = torch.mean(enhanced_features, dim=1)  # [batch_size, hidden_dim]
            grid_value_hidden = combined_state  # [batch_size, hidden_dim]
            
            # Project to memory dimensions
            grid_key = self.h_blocks[0].memory_key_proj(grid_key_hidden)  # [batch_size, memory_dim]
            grid_value = self.h_blocks[0].memory_value_proj(grid_value_hidden)  # [batch_size, memory_dim]
            
            for i in range(batch_size):
                self.h_blocks[0].memory.write(
                    grid_key[i:i+1], grid_value[i:i+1], puzzle_ids[i].item()
                )
        
        # Prepare outputs
        outputs = {}
        if 'logits' in return_keys:
            outputs['logits'] = logits
        if 'h_state' in return_keys:
            outputs['h_state'] = h_state
        if 'l_state' in return_keys:
            outputs['l_state'] = l_state
        
        # Metrics
        metrics = {
            'loss': loss.detach(),
            'count': torch.ones(batch_size, device=loss.device)
        }
        
        # Check if finished (simple halting condition)
        finished = carry['memory_state']['step_count'] >= 10  # Max 10 steps
        
        return carry, loss, metrics, outputs, finished


class EnhancedACTLossHead(nn.Module):
    """
    Enhanced loss head with verification integration.
    """
    
    def __init__(self, model: EnhancedHierarchicalReasoningModel, loss_type: str = "stablemax_cross_entropy"):
        super().__init__()
        self.model = model
        self.loss_type = loss_type
        
        # Verification integration
        self.verifier_registry = model.verifier_registry
        
        # Verification loss weight
        self.verification_loss_weight = 0.1
        
    def forward(self, carry: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], 
                return_keys: List[str] = []) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, 
                                                     Dict[str, torch.Tensor], Dict[str, torch.Tensor], bool]:
        """
        Forward pass with verification.
        
        Args:
            carry: carry state
            batch: batch dictionary
            return_keys: keys to return
            
        Returns:
            carry: updated carry state
            loss: loss value
            metrics: metrics dictionary
            outputs: output dictionary
            finished: whether computation is finished
        """
        # Forward through model
        carry, loss, metrics, outputs, finished = self.model(carry, batch, return_keys)
        
        # Add verification if grid output is available
        if 'grid_output' in batch and 'grid_input' in batch:
            grid_output = batch['grid_output']
            grid_input = batch['grid_input']
            
            # Determine task type (simplified)
            task_type = self._determine_task_type(grid_input)
            
            # Verify output
            verification_result = self.verifier_registry.verify(
                grid_output, task_type, input_grid=grid_input
            )
            
            # Add verification loss
            if not verification_result['ok'].all():
                verification_loss = torch.mean(verification_result['feedback'])
                loss = loss + self.verification_loss_weight * verification_loss
                
                # Add verification metrics
                metrics['verification_loss'] = verification_loss.detach()
                metrics['verification_ok'] = verification_result['ok'].float().mean()
        
        return carry, loss, metrics, outputs, finished
    
    def _determine_task_type(self, grid_input: torch.Tensor) -> str:
        """
        Determine task type from input grid.
        
        Args:
            grid_input: [batch_size, grid_size, grid_size] - input grid
            
        Returns:
            task_type: type of task
        """
        # Simple heuristic: if grid has 9x9 and values 1-9, likely Sudoku
        if grid_input.shape[-1] == 9 and grid_input.shape[-2] == 9:
            unique_values = torch.unique(grid_input)
            if len(unique_values) <= 10 and torch.all(unique_values < 10):
                return "sudoku"
        
        # Default to maze
        return "maze"
