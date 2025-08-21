import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, Any
import einops


class ConstraintPropagator(nn.Module):
    """
    Neural constraint propagator for Sudoku-style and other constraint satisfaction problems.
    Can handle grid-based constraints with differentiable operations.
    """
    
    def __init__(self, grid_size: int, num_colors: int, hidden_dim: int = 128):
        super().__init__()
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.hidden_dim = hidden_dim
        
        # Constraint encoders
        self.row_constraint_encoder = nn.Sequential(
            nn.Linear(grid_size * num_colors, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.col_constraint_encoder = nn.Sequential(
            nn.Linear(grid_size * num_colors, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.box_constraint_encoder = nn.Sequential(
            nn.Linear(grid_size * num_colors, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Constraint violation detector
        self.violation_detector = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_colors)
        )
        
        # Constraint propagation network (grid_onehot + violations + constraints)
        self.propagation_net = nn.Sequential(
            nn.Linear(num_colors + num_colors + hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_colors)
        )
        
        # Output projection
        self.output_proj = nn.Linear(num_colors, num_colors)
        
    def extract_constraints(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract row, column, and box constraints from grid.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            
        Returns:
            row_constraints: [batch_size, grid_size, num_colors] - row constraints
            col_constraints: [batch_size, grid_size, num_colors] - column constraints
            box_constraints: [batch_size, grid_size, num_colors] - box constraints
        """
        batch_size = grid.shape[0]
        
        # Clamp grid values to valid range and one-hot encode
        grid_clamped = torch.clamp(grid.long(), 0, self.num_colors - 1)
        grid_onehot = F.one_hot(grid_clamped, num_classes=self.num_colors).float()
        
        # Extract row constraints
        row_constraints = []
        for i in range(self.grid_size):
            row = grid_onehot[:, i, :, :]  # [batch_size, grid_size, num_colors]
            row_flat = row.reshape(batch_size, -1)  # [batch_size, grid_size * num_colors]
            row_encoded = self.row_constraint_encoder(row_flat)
            row_constraints.append(row_encoded)
        row_constraints = torch.stack(row_constraints, dim=1)  # [batch_size, grid_size, hidden_dim]
        
        # Extract column constraints
        col_constraints = []
        for j in range(self.grid_size):
            col = grid_onehot[:, :, j, :]  # [batch_size, grid_size, num_colors]
            col_flat = col.reshape(batch_size, -1)  # [batch_size, grid_size * num_colors]
            col_encoded = self.col_constraint_encoder(col_flat)
            col_constraints.append(col_encoded)
        col_constraints = torch.stack(col_constraints, dim=1)  # [batch_size, grid_size, hidden_dim]
        
        # Extract box constraints (for 3x3 boxes in 9x9 grid)
        box_size = int(np.sqrt(self.grid_size))
        box_constraints = []
        for box_i in range(box_size):
            for box_j in range(box_size):
                start_i, start_j = box_i * box_size, box_j * box_size
                end_i, end_j = start_i + box_size, start_j + box_size
                box = grid_onehot[:, start_i:end_i, start_j:end_j, :]  # [batch_size, box_size, box_size, num_colors]
                box_flat = box.reshape(batch_size, -1)  # [batch_size, box_size^2 * num_colors]
                box_encoded = self.box_constraint_encoder(box_flat)
                box_constraints.append(box_encoded)
        box_constraints = torch.stack(box_constraints, dim=1)  # [batch_size, grid_size, hidden_dim]
        
        return row_constraints, col_constraints, box_constraints
    
    def detect_violations(self, grid: torch.Tensor, row_constraints: torch.Tensor, 
                         col_constraints: torch.Tensor, box_constraints: torch.Tensor) -> torch.Tensor:
        """
        Detect constraint violations in the grid.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            row_constraints: [batch_size, grid_size, hidden_dim] - row constraints
            col_constraints: [batch_size, grid_size, hidden_dim] - column constraints
            box_constraints: [batch_size, grid_size, hidden_dim] - box constraints
            
        Returns:
            violations: [batch_size, grid_size, grid_size, num_colors] - violation scores
        """
        batch_size = grid.shape[0]
        
        # Clamp grid values to valid range and one-hot encode
        grid_clamped = torch.clamp(grid.long(), 0, self.num_colors - 1)
        grid_onehot = F.one_hot(grid_clamped, num_classes=self.num_colors).float()
        
        # Get constraints for each position (simplified approach)
        # Expand constraints to match grid dimensions
        pos_row_constraints = row_constraints.unsqueeze(2).expand(-1, -1, self.grid_size, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        pos_col_constraints = col_constraints.unsqueeze(1).expand(-1, self.grid_size, -1, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        
        # For box constraints, use simplified approach (handle extra dimensions)
        # Reshape to remove extra dimensions and expand to grid size
        box_reshaped = box_constraints.reshape(batch_size, self.grid_size, -1)  # [batch_size, grid_size, hidden_dim]
        pos_box_constraints = box_reshaped.unsqueeze(1).expand(-1, self.grid_size, -1, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        
        # Combine constraints
        combined_constraints = torch.cat([pos_row_constraints, pos_col_constraints, pos_box_constraints], dim=-1)
        
        # Detect violations
        violations = self.violation_detector(combined_constraints)  # [batch_size, grid_size, grid_size, num_colors]
        
        return violations
    
    def propagate_constraints(self, grid: torch.Tensor, violations: torch.Tensor,
                            row_constraints: torch.Tensor, col_constraints: torch.Tensor, 
                            box_constraints: torch.Tensor) -> torch.Tensor:
        """
        Propagate constraints to update grid probabilities.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            violations: [batch_size, grid_size, grid_size, num_colors] - violation scores
            row_constraints: [batch_size, grid_size, hidden_dim] - row constraints
            col_constraints: [batch_size, grid_size, hidden_dim] - column constraints
            box_constraints: [batch_size, grid_size, hidden_dim] - box constraints
            
        Returns:
            updated_grid: [batch_size, grid_size, grid_size, num_colors] - updated probabilities
        """
        batch_size = grid.shape[0]
        
        # Clamp grid values to valid range and one-hot encode
        grid_clamped = torch.clamp(grid.long(), 0, self.num_colors - 1)
        grid_onehot = F.one_hot(grid_clamped, num_classes=self.num_colors).float()
        
        # Get constraints for each position (same as in detect_violations)
        # Expand constraints to match grid dimensions
        pos_row_constraints = row_constraints.unsqueeze(2).expand(-1, -1, self.grid_size, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        pos_col_constraints = col_constraints.unsqueeze(1).expand(-1, self.grid_size, -1, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        
        # For box constraints, use simplified approach (handle extra dimensions)
        # Reshape to remove extra dimensions and expand to grid size
        box_reshaped = box_constraints.reshape(batch_size, self.grid_size, -1)  # [batch_size, grid_size, hidden_dim]
        pos_box_constraints = box_reshaped.unsqueeze(1).expand(-1, self.grid_size, -1, -1)  # [batch_size, grid_size, grid_size, hidden_dim]
        
        # Combine constraints
        combined_constraints = torch.cat([pos_row_constraints, pos_col_constraints, pos_box_constraints], dim=-1)
        
        # Combine current grid state with violations and constraints
        combined_input = torch.cat([grid_onehot, violations, combined_constraints], dim=-1)
        
        # Propagate constraints
        propagated = self.propagation_net(combined_input)  # [batch_size, grid_size, grid_size, num_colors]
        
        # Apply softmax to get probabilities
        updated_grid = F.softmax(propagated, dim=-1)
        
        return updated_grid
    
    def forward(self, grid: torch.Tensor, num_iterations: int = 3) -> Dict[str, torch.Tensor]:
        """
        Apply constraint propagation to grid.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - input grid
            num_iterations: number of propagation iterations
            
        Returns:
            output_dict: dictionary containing:
                - updated_grid: [batch_size, grid_size, grid_size, num_colors] - final probabilities
                - violations: [batch_size, grid_size, grid_size, num_colors] - violation scores
                - constraint_satisfaction: [batch_size] - overall satisfaction score
        """
        batch_size = grid.shape[0]
        
        # Extract constraints
        row_constraints, col_constraints, box_constraints = self.extract_constraints(grid)
        
        # Initialize with current grid
        current_grid = grid
        
        # Iterative constraint propagation
        for iteration in range(num_iterations):
            # Detect violations
            violations = self.detect_violations(current_grid, row_constraints, col_constraints, box_constraints)
            
            # Propagate constraints
            updated_probs = self.propagate_constraints(current_grid, violations, row_constraints, col_constraints, box_constraints)
            
            # Update grid (convert probabilities back to discrete grid)
            current_grid = torch.argmax(updated_probs, dim=-1)
        
        # Final violation detection
        final_violations = self.detect_violations(current_grid, row_constraints, col_constraints, box_constraints)
        
        # Compute constraint satisfaction score
        violation_magnitude = torch.norm(final_violations, p=2, dim=-1)  # [batch_size, grid_size, grid_size]
        constraint_satisfaction = 1.0 - torch.mean(violation_magnitude, dim=(1, 2))  # [batch_size]
        
        return {
            'updated_grid': updated_probs,
            'violations': final_violations,
            'constraint_satisfaction': constraint_satisfaction,
            'row_constraints': row_constraints,
            'col_constraints': col_constraints,
            'box_constraints': box_constraints
        }


class SudokuConstraintPropagator(ConstraintPropagator):
    """
    Specialized constraint propagator for Sudoku puzzles.
    """
    
    def __init__(self, grid_size: int = 9):
        super().__init__(grid_size=grid_size, num_colors=grid_size, hidden_dim=128)
        
        # Sudoku-specific constraint checker
        self.sudoku_checker = nn.Sequential(
            nn.Linear(grid_size * 3, 64),  # row + col + box
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def check_sudoku_validity(self, grid: torch.Tensor) -> torch.Tensor:
        """
        Check if a Sudoku grid is valid.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - Sudoku grid
            
        Returns:
            validity: [batch_size] - validity scores
        """
        batch_size = grid.shape[0]
        
        # Check rows
        row_valid = []
        for i in range(self.grid_size):
            row = grid[:, i, :]  # [batch_size, grid_size]
            row_clamped = torch.clamp(row.long(), 0, self.grid_size - 1)
            row_onehot = F.one_hot(row_clamped, num_classes=self.grid_size).float()
            row_sum = torch.sum(row_onehot, dim=1)  # [batch_size, grid_size]
            row_valid.append(torch.all(row_sum == 1.0, dim=1))  # [batch_size]
        row_valid = torch.stack(row_valid, dim=1)  # [batch_size, grid_size]
        
        # Check columns
        col_valid = []
        for j in range(self.grid_size):
            col = grid[:, :, j]  # [batch_size, grid_size]
            col_clamped = torch.clamp(col.long(), 0, self.grid_size - 1)
            col_onehot = F.one_hot(col_clamped, num_classes=self.grid_size).float()
            col_sum = torch.sum(col_onehot, dim=1)  # [batch_size, grid_size]
            col_valid.append(torch.all(col_sum == 1.0, dim=1))  # [batch_size]
        col_valid = torch.stack(col_valid, dim=1)  # [batch_size, grid_size]
        
        # Check 3x3 boxes
        box_size = int(np.sqrt(self.grid_size))
        box_valid = []
        for box_i in range(box_size):
            for box_j in range(box_size):
                start_i, start_j = box_i * box_size, box_j * box_size
                end_i, end_j = start_i + box_size, start_j + box_size
                box = grid[:, start_i:end_i, start_j:end_j]  # [batch_size, box_size, box_size]
                box_flat = box.reshape(batch_size, -1)  # [batch_size, box_size^2]
                box_clamped = torch.clamp(box_flat.long(), 0, self.grid_size - 1)
                box_onehot = F.one_hot(box_clamped, num_classes=self.grid_size).float()
                box_sum = torch.sum(box_onehot, dim=1)  # [batch_size, grid_size]
                box_valid.append(torch.all(box_sum == 1.0, dim=1))  # [batch_size]
        box_valid = torch.stack(box_valid, dim=1)  # [batch_size, grid_size]
        
        # Combine all checks
        all_valid = torch.cat([row_valid, col_valid, box_valid], dim=1)  # [batch_size, grid_size * 3]
        validity = torch.all(all_valid, dim=1).float()  # [batch_size]
        
        return validity
    
    def forward(self, grid: torch.Tensor, num_iterations: int = 3) -> Dict[str, torch.Tensor]:
        """
        Apply Sudoku-specific constraint propagation.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - input Sudoku grid
            num_iterations: number of propagation iterations
            
        Returns:
            output_dict: dictionary with Sudoku-specific outputs
        """
        # Call parent forward method
        base_output = super().forward(grid, num_iterations)
        
        # Add Sudoku-specific validity check
        validity = self.check_sudoku_validity(grid)
        
        # Update output dictionary
        base_output['sudoku_validity'] = validity
        base_output['is_complete_solution'] = validity.bool() & (torch.all(grid != 0, dim=(1, 2)))
        
        return base_output
