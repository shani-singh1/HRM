import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from typing import Tuple, Optional


class GraphBuilder(nn.Module):
    """
    Builds graphs from object slots by computing spatial and semantic relations.
    """
    
    def __init__(self, slot_dim: int, edge_dim: int = 32, num_heads: int = 4):
        super().__init__()
        self.slot_dim = slot_dim
        self.edge_dim = edge_dim
        
        # Spatial relation encoder
        self.spatial_encoder = nn.Sequential(
            nn.Linear(4, 16),  # 4 spatial features: dx, dy, distance, angle
            nn.ReLU(),
            nn.Linear(16, edge_dim)
        )
        
        # Semantic relation encoder
        self.semantic_encoder = nn.Sequential(
            nn.Linear(slot_dim * 2, slot_dim),  # Concatenated slot features
            nn.ReLU(),
            nn.Linear(slot_dim, edge_dim)
        )
        
        # Multi-head attention for edge weighting
        self.edge_attention = nn.MultiheadAttention(
            embed_dim=edge_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Edge type classifier
        self.edge_classifier = nn.Sequential(
            nn.Linear(edge_dim, edge_dim // 2),
            nn.ReLU(),
            nn.Linear(edge_dim // 2, 1)
        )
        
    def compute_spatial_features(self, slot_masks: torch.Tensor) -> torch.Tensor:
        """
        Compute spatial features between slot pairs.
        
        Args:
            slot_masks: [batch_size, num_slots, grid_size, grid_size] - attention masks
            
        Returns:
            spatial_features: [batch_size, num_slots, num_slots, 4] - spatial relations
        """
        batch_size, num_slots, grid_size, _ = slot_masks.shape
        
        # Compute centroids for each slot
        y_coords, x_coords = torch.meshgrid(
            torch.arange(grid_size, device=slot_masks.device, dtype=torch.float32),
            torch.arange(grid_size, device=slot_masks.device, dtype=torch.float32),
            indexing='ij'
        )
        
        # Expand for batch dimension
        y_coords = y_coords.unsqueeze(0).unsqueeze(0)  # [1, 1, grid_size, grid_size]
        x_coords = x_coords.unsqueeze(0).unsqueeze(0)  # [1, 1, grid_size, grid_size]
        
        # Compute weighted centroids
        slot_masks_norm = F.softmax(slot_masks.view(batch_size, num_slots, -1), dim=-1)
        slot_masks_norm = slot_masks_norm.view(batch_size, num_slots, grid_size, grid_size)
        
        # Weighted average of coordinates
        centroid_y = torch.sum(slot_masks_norm * y_coords, dim=(2, 3))  # [batch_size, num_slots]
        centroid_x = torch.sum(slot_masks_norm * x_coords, dim=(2, 3))  # [batch_size, num_slots]
        
        # Compute pairwise spatial features
        spatial_features = []
        for i in range(num_slots):
            for j in range(num_slots):
                if i == j:
                    # Self-connection
                    dx = torch.zeros(batch_size, device=slot_masks.device)
                    dy = torch.zeros(batch_size, device=slot_masks.device)
                    distance = torch.zeros(batch_size, device=slot_masks.device)
                    angle = torch.zeros(batch_size, device=slot_masks.device)
                else:
                    # Compute spatial relation
                    dx = centroid_x[:, j] - centroid_x[:, i]
                    dy = centroid_y[:, j] - centroid_y[:, i]
                    distance = torch.sqrt(dx**2 + dy**2 + 1e-8)
                    angle = torch.atan2(dy, dx)
                
                spatial_features.append(torch.stack([dx, dy, distance, angle], dim=1))
        
        spatial_features = torch.stack(spatial_features, dim=1)  # [batch_size, num_slots*num_slots, 4]
        spatial_features = spatial_features.view(batch_size, num_slots, num_slots, 4)
        
        return spatial_features
    
    def forward(self, slots: torch.Tensor, slot_masks: torch.Tensor, threshold: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build graph from slots.
        
        Args:
            slots: [batch_size, num_slots, slot_dim] - object representations
            slot_masks: [batch_size, num_slots, grid_size, grid_size] - attention masks
            threshold: threshold for edge existence
            
        Returns:
            adjacency: [batch_size, num_slots, num_slots] - binary adjacency matrix
            edge_features: [batch_size, num_slots, num_slots, edge_dim] - edge features
        """
        batch_size, num_slots, slot_dim = slots.shape
        
        # Compute spatial features
        spatial_features = self.compute_spatial_features(slot_masks)  # [batch_size, num_slots, num_slots, 4]
        
        # Encode spatial relations
        spatial_encoded = self.spatial_encoder(spatial_features.view(-1, 4))
        spatial_encoded = spatial_encoded.view(batch_size, num_slots, num_slots, self.edge_dim)
        
        # Encode semantic relations
        # Concatenate slot pairs
        slots_i = slots.unsqueeze(2).expand(-1, -1, num_slots, -1)  # [batch_size, num_slots, num_slots, slot_dim]
        slots_j = slots.unsqueeze(1).expand(-1, num_slots, -1, -1)  # [batch_size, num_slots, num_slots, slot_dim]
        slot_pairs = torch.cat([slots_i, slots_j], dim=-1)  # [batch_size, num_slots, num_slots, slot_dim*2]
        
        semantic_encoded = self.semantic_encoder(slot_pairs.view(-1, slot_dim * 2))
        semantic_encoded = semantic_encoded.view(batch_size, num_slots, num_slots, self.edge_dim)
        
        # Combine spatial and semantic features
        edge_features = spatial_encoded + semantic_encoded
        
        # Apply attention to edge features
        edge_features_flat = edge_features.view(batch_size * num_slots, num_slots, self.edge_dim)
        edge_features_attended, _ = self.edge_attention(
            edge_features_flat, edge_features_flat, edge_features_flat
        )
        edge_features = edge_features_attended.view(batch_size, num_slots, num_slots, self.edge_dim)
        
        # Compute edge existence scores
        edge_scores = self.edge_classifier(edge_features).squeeze(-1)  # [batch_size, num_slots, num_slots]
        
        # Create adjacency matrix
        adjacency = (edge_scores > threshold).float()
        
        # Ensure self-connections
        adjacency = adjacency + torch.eye(num_slots, device=adjacency.device).unsqueeze(0)
        adjacency = torch.clamp(adjacency, 0, 1)
        
        return adjacency, edge_features


class GraphConvolution(nn.Module):
    """
    Graph convolution layer for message passing on the slot graph.
    """
    
    def __init__(self, input_dim: int, output_dim: int, edge_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.edge_dim = edge_dim
        
        # Node feature transformation
        self.node_transform = nn.Linear(input_dim, output_dim)
        
        # Edge feature transformation
        self.edge_transform = nn.Linear(edge_dim, output_dim)
        
        # Message aggregation
        self.message_mlp = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim)
        )
        
        # Output projection
        self.output_proj = nn.Linear(output_dim, output_dim)
        
    def forward(self, node_features: torch.Tensor, adjacency: torch.Tensor, edge_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            node_features: [batch_size, num_nodes, input_dim]
            adjacency: [batch_size, num_nodes, num_nodes]
            edge_features: [batch_size, num_nodes, num_nodes, edge_dim]
            
        Returns:
            updated_features: [batch_size, num_nodes, output_dim]
        """
        batch_size, num_nodes, _ = node_features.shape
        
        # Transform node features
        transformed_nodes = self.node_transform(node_features)  # [batch_size, num_nodes, output_dim]
        
        # Transform edge features
        transformed_edges = self.edge_transform(edge_features)  # [batch_size, num_nodes, num_nodes, output_dim]
        
        # Compute messages
        # Expand node features for pairwise computation
        nodes_i = transformed_nodes.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        nodes_j = transformed_nodes.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        
        # Combine node and edge features
        messages = torch.cat([nodes_j, transformed_edges], dim=-1)  # [batch_size, num_nodes, num_nodes, output_dim*2]
        messages = self.message_mlp(messages)  # [batch_size, num_nodes, num_nodes, output_dim]
        
        # Aggregate messages using adjacency
        adjacency_expanded = adjacency.unsqueeze(-1)  # [batch_size, num_nodes, num_nodes, 1]
        aggregated_messages = torch.sum(messages * adjacency_expanded, dim=2)  # [batch_size, num_nodes, output_dim]
        
        # Combine with original features
        updated_features = transformed_nodes + aggregated_messages
        updated_features = self.output_proj(updated_features)
        
        return updated_features


class SlotGraphNetwork(nn.Module):
    """
    Complete slot-to-graph network with multiple graph convolution layers.
    """
    
    def __init__(self, slot_dim: int, num_layers: int = 3, edge_dim: int = 32):
        super().__init__()
        self.slot_dim = slot_dim
        self.edge_dim = edge_dim
        
        # Graph builder
        self.graph_builder = GraphBuilder(slot_dim, edge_dim)
        
        # Graph convolution layers
        self.graph_layers = nn.ModuleList([
            GraphConvolution(slot_dim, slot_dim, edge_dim)
            for _ in range(num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(slot_dim, slot_dim)
        
    def forward(self, slots: torch.Tensor, slot_masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: [batch_size, num_slots, slot_dim] - object representations
            slot_masks: [batch_size, num_slots, grid_size, grid_size] - attention masks
            
        Returns:
            updated_slots: [batch_size, num_slots, slot_dim] - updated object representations
            adjacency: [batch_size, num_slots, num_slots] - adjacency matrix
            edge_features: [batch_size, num_slots, num_slots, edge_dim] - edge features
        """
        # Build graph
        adjacency, edge_features = self.graph_builder(slots, slot_masks)
        
        # Apply graph convolutions
        current_slots = slots
        for layer in self.graph_layers:
            current_slots = layer(current_slots, adjacency, edge_features)
            current_slots = F.relu(current_slots)  # Add non-linearity
        
        # Final projection
        updated_slots = self.output_proj(current_slots)
        
        return updated_slots, adjacency, edge_features
