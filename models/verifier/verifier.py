import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Union
import einops


class BaseVerifier(nn.Module):
    """
    Base class for domain-specific verifiers.
    """
    
    def __init__(self, grid_size: int, num_colors: int):
        super().__init__()
        self.grid_size = grid_size
        self.num_colors = num_colors
        
    def verify(self, output: torch.Tensor, task_type: str, **kwargs) -> Dict[str, Any]:
        """
        Verify output against task-specific constraints.
        
        Args:
            output: [batch_size, grid_size, grid_size] - candidate output
            task_type: type of task for verification
            **kwargs: additional task-specific parameters
            
        Returns:
            verification_result: dictionary with verification results
        """
        raise NotImplementedError("Subclasses must implement verify method")


class SudokuVerifier(BaseVerifier):
    """
    Verifier for Sudoku puzzles.
    """
    
    def __init__(self, grid_size: int = 9):
        super().__init__(grid_size=grid_size, num_colors=grid_size)
        
        # Neural constraint checker
        self.constraint_checker = nn.Sequential(
            nn.Linear(grid_size * 3, 64),  # row + col + box constraints
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # Feedback generator
        self.feedback_generator = nn.Sequential(
            nn.Linear(grid_size * grid_size + 1, 128),  # grid + validity flag
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, grid_size * grid_size)  # feedback for each cell
        )
    
    def check_row_constraints(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Check row constraints.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - Sudoku grid
            
        Returns:
            row_valid: [batch_size, grid_size] - validity per row
            row_violations: [batch_size, grid_size, grid_size] - violation details
        """
        batch_size = grid.shape[0]
        
        # One-hot encode grid (values 0-8, so 9 classes)
        grid_onehot = F.one_hot(grid.long(), num_classes=self.grid_size).float()
        
        # Check each row
        row_valid = []
        row_violations = []
        
        for i in range(self.grid_size):
            row = grid_onehot[:, i, :, :]  # [batch_size, grid_size, num_colors]
            row_sum = torch.sum(row, dim=1)  # [batch_size, num_colors]
            
            # Check if each number appears exactly once (exclude 0 from validation)
            non_zero_sum = row_sum[:, 1:]  # Exclude 0 (empty cells)
            is_valid = torch.all((non_zero_sum == 0) | (non_zero_sum == 1), dim=1)  # [batch_size]
            row_valid.append(is_valid)
            
            # Compute violations for this row only
            violations = torch.zeros(batch_size, self.grid_size, device=grid.device)
            for j in range(self.grid_size):
                for k in range(j + 1, self.grid_size):
                    # If both cells have the same non-zero value, mark as violation
                    same_value = (grid[:, i, j] == grid[:, i, k]) & (grid[:, i, j] != 0)
                    violations[:, j] += same_value.float()
                    violations[:, k] += same_value.float()
            
            row_violations.append(violations)
        
        row_valid = torch.stack(row_valid, dim=1)  # [batch_size, grid_size]
        row_violations = torch.stack(row_violations, dim=1)  # [batch_size, grid_size, grid_size]
        
        return row_valid, row_violations
    
    def check_col_constraints(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Check column constraints.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - Sudoku grid
            
        Returns:
            col_valid: [batch_size, grid_size] - validity per column
            col_violations: [batch_size, grid_size, grid_size] - violation details
        """
        batch_size = grid.shape[0]
        
        # One-hot encode grid (values 0-8, so 9 classes)
        grid_onehot = F.one_hot(grid.long(), num_classes=self.grid_size).float()
        
        # Check each column
        col_valid = []
        col_violations = []
        
        for j in range(self.grid_size):
            col = grid_onehot[:, :, j, :]  # [batch_size, grid_size, num_colors]
            col_sum = torch.sum(col, dim=1)  # [batch_size, num_colors]
            
            # Check if each number appears exactly once (exclude 0 from validation)
            non_zero_sum = col_sum[:, 1:]  # Exclude 0 (empty cells)
            is_valid = torch.all((non_zero_sum == 0) | (non_zero_sum == 1), dim=1)  # [batch_size]
            col_valid.append(is_valid)
            
            # Compute violations for this column only
            violations = torch.zeros(batch_size, self.grid_size, device=grid.device)
            for i in range(self.grid_size):
                for k in range(i + 1, self.grid_size):
                    # If both cells have the same non-zero value, mark as violation
                    same_value = (grid[:, i, j] == grid[:, k, j]) & (grid[:, i, j] != 0)
                    violations[:, i] += same_value.float()
                    violations[:, k] += same_value.float()
            
            col_violations.append(violations)
        
        col_valid = torch.stack(col_valid, dim=1)  # [batch_size, grid_size]
        col_violations = torch.stack(col_violations, dim=1)  # [batch_size, grid_size, grid_size]
        
        return col_valid, col_violations
    
    def check_box_constraints(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Check 3x3 box constraints.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - Sudoku grid
            
        Returns:
            box_valid: [batch_size, grid_size] - validity per box
            box_violations: [batch_size, grid_size, grid_size] - violation details
        """
        batch_size = grid.shape[0]
        box_size = int(np.sqrt(self.grid_size))
        
        # One-hot encode grid (values 0-8, so 9 classes)
        grid_onehot = F.one_hot(grid.long(), num_classes=self.grid_size).float()
        
        # Check each 3x3 box
        box_valid = []
        box_violations = []
        
        for box_i in range(box_size):
            for box_j in range(box_size):
                start_i, start_j = box_i * box_size, box_j * box_size
                end_i, end_j = start_i + box_size, start_j + box_size
                
                box = grid[:, start_i:end_i, start_j:end_j]  # [batch_size, box_size, box_size]
                box_onehot = F.one_hot(box.long(), num_classes=self.grid_size).float()
                box_flat = box_onehot.reshape(batch_size, -1, self.grid_size)  # [batch_size, box_size^2, num_colors]
                box_sum = torch.sum(box_flat, dim=1)  # [batch_size, num_colors]
                
                # Check if each number appears exactly once (exclude 0 from validation)
                non_zero_sum = box_sum[:, 1:]  # Exclude 0 (empty cells)
                is_valid = torch.all((non_zero_sum == 0) | (non_zero_sum == 1), dim=1)  # [batch_size]
                box_valid.append(is_valid)
                
                # Compute violations within this box only
                violations = torch.zeros(batch_size, box_size * box_size, device=grid.device)
                for i in range(box_size):
                    for j in range(box_size):
                        for k in range(box_size):
                            for l in range(box_size):
                                if (i, j) != (k, l):
                                    # If both cells have the same non-zero value, mark as violation
                                    same_value = (box[:, i, j] == box[:, k, l]) & (box[:, i, j] != 0)
                                    violations[:, i * box_size + j] += same_value.float()
                                    violations[:, k * box_size + l] += same_value.float()
                
                box_violations.append(violations)
        
        box_valid = torch.stack(box_valid, dim=1)  # [batch_size, grid_size]
        box_violations = torch.stack(box_violations, dim=1)  # [batch_size, grid_size, box_size * box_size]
        
        return box_valid, box_violations
    
    def verify(self, output: torch.Tensor, task_type: str = "sudoku", **kwargs) -> Dict[str, Any]:
        """
        Verify Sudoku output.
        
        Args:
            output: [batch_size, grid_size, grid_size] - candidate output
            task_type: should be "sudoku"
            **kwargs: additional parameters
            
        Returns:
            verification_result: dictionary with verification results
        """
        if task_type != "sudoku":
            raise ValueError(f"SudokuVerifier only supports 'sudoku' task type, got {task_type}")
        
        batch_size = output.shape[0]
        
        # Check all constraints
        row_valid, row_violations = self.check_row_constraints(output)
        col_valid, col_violations = self.check_col_constraints(output)
        box_valid, box_violations = self.check_box_constraints(output)
        
        # Overall validity
        all_valid = row_valid & col_valid & box_valid
        overall_valid = torch.all(all_valid, dim=1)  # [batch_size]
        
        # Check completeness (no zeros)
        is_complete = torch.all(output != 0, dim=(1, 2))  # [batch_size]
        
        # Generate feedback (use row violations as representative)
        feedback = self.generate_feedback(output, overall_valid, row_violations)
        
        # Compute constraint satisfaction score
        constraint_scores = torch.mean(all_valid.float(), dim=1)  # [batch_size]
        
        return {
            'ok': overall_valid,
            'is_complete': is_complete,
            'constraint_satisfaction': constraint_scores,
            'row_valid': row_valid,
            'col_valid': col_valid,
            'box_valid': box_valid,
            'row_violations': row_violations,
            'col_violations': col_violations,
            'box_violations': box_violations,
            'feedback': feedback,
            'task_type': task_type
        }
    
    def generate_feedback(self, grid: torch.Tensor, is_valid: torch.Tensor, 
                         violations: torch.Tensor) -> torch.Tensor:
        """
        Generate structured feedback for invalid grids.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - Sudoku grid
            is_valid: [batch_size] - validity flag
            violations: [batch_size, grid_size, grid_size] - violation scores
            
        Returns:
            feedback: [batch_size, grid_size, grid_size] - feedback for each cell
        """
        batch_size = grid.shape[0]
        
        # Flatten grid and add validity flag
        grid_flat = grid.reshape(batch_size, -1)  # [batch_size, grid_size^2]
        validity_flag = is_valid.float().unsqueeze(-1)  # [batch_size, 1]
        
        # Combine input
        combined_input = torch.cat([grid_flat, validity_flag], dim=-1)  # [batch_size, grid_size^2 + 1]
        
        # Generate feedback
        feedback_flat = self.feedback_generator(combined_input)  # [batch_size, grid_size^2]
        feedback = feedback_flat.reshape(batch_size, self.grid_size, self.grid_size)
        
        # Add violation information (sum row violations across rows)
        if violations.dim() == 3:  # [batch_size, grid_size, grid_size]
            violations_summary = torch.sum(violations, dim=1, keepdim=True).expand(-1, self.grid_size, self.grid_size)
            feedback = feedback + violations_summary
        else:
            feedback = feedback
        
        return feedback


class MazeVerifier(BaseVerifier):
    """
    Verifier for maze pathfinding tasks.
    """
    
    def __init__(self, grid_size: int, num_colors: int):
        super().__init__(grid_size=grid_size, num_colors=num_colors)
        
        # Path connectivity checker
        self.connectivity_checker = nn.Sequential(
            nn.Linear(grid_size * grid_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Optimality checker
        self.optimality_checker = nn.Sequential(
            nn.Linear(grid_size * grid_size * 2, 128),  # input + output
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def find_start_end(self, grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find start and end positions in maze.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - maze grid
            
        Returns:
            start_pos: [batch_size, 2] - start positions (row, col)
            end_pos: [batch_size, 2] - end positions (row, col)
        """
        batch_size = grid.shape[0]
        
        # Find start (usually marked as 1) and end (usually marked as 2)
        start_pos = torch.zeros(batch_size, 2, dtype=torch.long, device=grid.device)
        end_pos = torch.zeros(batch_size, 2, dtype=torch.long, device=grid.device)
        
        for b in range(batch_size):
            # Find start (value 1)
            start_indices = torch.where(grid[b] == 1)
            if len(start_indices[0]) > 0:
                start_pos[b, 0] = start_indices[0][0]
                start_pos[b, 1] = start_indices[1][0]
            
            # Find end (value 2)
            end_indices = torch.where(grid[b] == 2)
            if len(end_indices[0]) > 0:
                end_pos[b, 0] = end_indices[0][0]
                end_pos[b, 1] = end_indices[1][0]
        
        return start_pos, end_pos
    
    def check_path_connectivity(self, output: torch.Tensor, start_pos: torch.Tensor, 
                               end_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Check if there's a valid path from start to end.
        
        Args:
            output: [batch_size, grid_size, grid_size] - output grid
            start_pos: [batch_size, 2] - start positions
            end_pos: [batch_size, 2] - end positions
            
        Returns:
            is_connected: [batch_size] - connectivity flag
            path_length: [batch_size] - path length
        """
        batch_size = output.shape[0]
        
        # Simple connectivity check using flood fill
        is_connected = torch.zeros(batch_size, dtype=torch.bool, device=output.device)
        path_length = torch.zeros(batch_size, dtype=torch.long, device=output.device)
        
        for b in range(batch_size):
            # Create visited mask
            visited = torch.zeros(self.grid_size, self.grid_size, dtype=torch.bool, device=output.device)
            
            # Start BFS from start position
            queue = [(start_pos[b, 0].item(), start_pos[b, 1].item())]
            visited[start_pos[b, 0], start_pos[b, 1]] = True
            current_length = 0
            
            while queue and current_length < self.grid_size * self.grid_size:
                current_length += 1
                current_i, current_j = queue.pop(0)
                
                # Check if we reached the end
                if current_i == end_pos[b, 0].item() and current_j == end_pos[b, 1].item():
                    is_connected[b] = True
                    path_length[b] = current_length
                    break
                
                # Check neighbors (up, down, left, right)
                neighbors = [
                    (current_i - 1, current_j),
                    (current_i + 1, current_j),
                    (current_i, current_j - 1),
                    (current_i, current_j + 1)
                ]
                
                for ni, nj in neighbors:
                    if (0 <= ni < self.grid_size and 0 <= nj < self.grid_size and
                        not visited[ni, nj] and output[b, ni, nj] != 0):  # 0 is wall
                        visited[ni, nj] = True
                        queue.append((ni, nj))
        
        return is_connected, path_length
    
    def verify(self, output: torch.Tensor, task_type: str = "maze", input_grid: Optional[torch.Tensor] = None, **kwargs) -> Dict[str, Any]:
        """
        Verify maze output.
        
        Args:
            output: [batch_size, grid_size, grid_size] - candidate output
            task_type: should be "maze"
            input_grid: [batch_size, grid_size, grid_size] - input maze (optional)
            **kwargs: additional parameters
            
        Returns:
            verification_result: dictionary with verification results
        """
        if task_type != "maze":
            raise ValueError(f"MazeVerifier only supports 'maze' task type, got {task_type}")
        
        batch_size = output.shape[0]
        
        # Find start and end positions
        if input_grid is not None:
            start_pos, end_pos = self.find_start_end(input_grid)
        else:
            start_pos, end_pos = self.find_start_end(output)
        
        # Check path connectivity
        is_connected, path_length = self.check_path_connectivity(output, start_pos, end_pos)
        
        # Check optimality if input is provided
        optimality_score = torch.ones(batch_size, device=output.device)
        if input_grid is not None:
            # Flatten both grids
            input_flat = input_grid.view(batch_size, -1)
            output_flat = output.view(batch_size, -1)
            
            # Combine for optimality check
            combined = torch.cat([input_flat, output_flat], dim=-1)
            optimality_score = torch.sigmoid(self.optimality_checker(combined)).squeeze(-1)
        
        # Generate feedback
        feedback = self.generate_feedback(output, is_connected, path_length)
        
        return {
            'ok': is_connected,
            'is_optimal': optimality_score > 0.5,
            'path_length': path_length,
            'optimality_score': optimality_score,
            'feedback': feedback,
            'task_type': task_type
        }
    
    def generate_feedback(self, grid: torch.Tensor, is_connected: torch.Tensor, 
                         path_length: torch.Tensor) -> torch.Tensor:
        """
        Generate feedback for maze outputs.
        
        Args:
            grid: [batch_size, grid_size, grid_size] - maze grid
            is_connected: [batch_size] - connectivity flag
            path_length: [batch_size] - path length
            
        Returns:
            feedback: [batch_size, grid_size, grid_size] - feedback for each cell
        """
        batch_size = grid.shape[0]
        
        # Simple feedback based on connectivity
        feedback = torch.zeros(batch_size, self.grid_size, self.grid_size, device=grid.device)
        
        for b in range(batch_size):
            if not is_connected[b]:
                # Mark all non-wall cells as potential issues
                feedback[b] = (grid[b] != 0).float()
            else:
                # Mark cells that might be suboptimal
                if path_length[b] > self.grid_size * 2:  # Long path
                    feedback[b] = (grid[b] != 0).float() * 0.5
        
        return feedback


class VerifierRegistry:
    """
    Registry for different types of verifiers.
    """
    
    def __init__(self):
        self.verifiers = {}
    
    def register_verifier(self, task_type: str, verifier: BaseVerifier):
        """
        Register a verifier for a specific task type.
        
        Args:
            task_type: type of task
            verifier: verifier instance
        """
        self.verifiers[task_type] = verifier
    
    def verify(self, output: torch.Tensor, task_type: str, **kwargs) -> Dict[str, Any]:
        """
        Verify output using appropriate verifier.
        
        Args:
            output: [batch_size, grid_size, grid_size] - candidate output
            task_type: type of task
            **kwargs: additional parameters
            
        Returns:
            verification_result: dictionary with verification results
        """
        if task_type not in self.verifiers:
            raise ValueError(f"No verifier registered for task type: {task_type}")
        
        verifier = self.verifiers[task_type]
        return verifier.verify(output, task_type, **kwargs)
    
    def get_available_task_types(self) -> List[str]:
        """
        Get list of available task types.
        
        Returns:
            task_types: list of registered task types
        """
        return list(self.verifiers.keys())


# Create default verifier registry with common verifiers
def create_default_verifier_registry() -> VerifierRegistry:
    """
    Create a default verifier registry with common verifiers.
    
    Returns:
        registry: VerifierRegistry with common verifiers
    """
    registry = VerifierRegistry()
    
    # Register Sudoku verifier
    sudoku_verifier = SudokuVerifier(grid_size=9)
    registry.register_verifier("sudoku", sudoku_verifier)
    
    # Register Maze verifier
    maze_verifier = MazeVerifier(grid_size=9, num_colors=5)
    registry.register_verifier("maze", maze_verifier)
    
    return registry
