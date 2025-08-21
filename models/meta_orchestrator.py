import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable
import einops


class CoreSelector(nn.Module):
    """
    Neural network that selects which algorithmic core to invoke.
    """
    
    def __init__(self, input_dim: int, num_cores: int, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.num_cores = num_cores
        self.hidden_dim = hidden_dim
        
        # Feature encoder
        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Core selection network
        self.core_selector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_cores)
        )
        
        # Cost estimator for each core
        self.cost_estimator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_cores)
        )
        
    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select core and estimate costs.
        
        Args:
            features: [batch_size, input_dim] - input features
            
        Returns:
            core_probs: [batch_size, num_cores] - core selection probabilities
            cost_estimates: [batch_size, num_cores] - estimated costs for each core
        """
        # Encode features
        encoded = self.feature_encoder(features)
        
        # Select core
        core_logits = self.core_selector(encoded)
        core_probs = F.softmax(core_logits, dim=-1)
        
        # Estimate costs
        cost_estimates = torch.sigmoid(self.cost_estimator(encoded))
        
        return core_probs, cost_estimates


class MetaOrchestrator(nn.Module):
    """
    Meta-orchestrator that manages multiple algorithmic cores and selects which one to use.
    """
    
    def __init__(self, input_dim: int, core_configs: Dict[str, Dict], hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.core_configs = core_configs
        self.hidden_dim = hidden_dim
        
        # Get core names
        self.core_names = list(core_configs.keys())
        self.num_cores = len(self.core_names)
        
        # Core selector
        self.core_selector = CoreSelector(input_dim, self.num_cores, hidden_dim)
        
        # Core instances (will be set externally)
        self.cores = nn.ModuleDict()
        
        # Core output projectors
        self.core_output_projectors = nn.ModuleDict()
        for core_name in self.core_names:
            config = core_configs[core_name]
            output_dim = config.get('output_dim', input_dim)
            self.core_output_projectors[core_name] = nn.Linear(output_dim, input_dim)
        
        # Integration network
        self.integration_net = nn.Sequential(
            nn.Linear(input_dim * (self.num_cores + 1), hidden_dim),  # +1 for original input
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # Core usage tracking
        self.core_usage_count = torch.zeros(self.num_cores)
        self.core_success_count = torch.zeros(self.num_cores)
        
    def register_core(self, core_name: str, core_instance: nn.Module):
        """
        Register an algorithmic core.
        
        Args:
            core_name: name of the core
            core_instance: the core module
        """
        if core_name not in self.core_names:
            raise ValueError(f"Core {core_name} not in configured cores: {self.core_names}")
        
        self.cores[core_name] = core_instance
    
    def select_core(self, features: torch.Tensor, temperature: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select which core to use.
        
        Args:
            features: [batch_size, input_dim] - input features
            temperature: temperature for softmax (higher = more exploration)
            
        Returns:
            core_probs: [batch_size, num_cores] - core selection probabilities
            cost_estimates: [batch_size, num_cores] - cost estimates
        """
        core_probs, cost_estimates = self.core_selector(features)
        
        # Apply temperature
        if temperature != 1.0:
            core_logits = torch.log(core_probs + 1e-8) / temperature
            core_probs = F.softmax(core_logits, dim=-1)
        
        return core_probs, cost_estimates
    
    def execute_core(self, core_name: str, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Execute a specific core.
        
        Args:
            core_name: name of the core to execute
            inputs: inputs for the core
            
        Returns:
            outputs: outputs from the core
        """
        if core_name not in self.cores:
            raise ValueError(f"Core {core_name} not registered")
        
        core = self.cores[core_name]
        outputs = core(**inputs)
        
        return outputs
    
    def forward(self, features: torch.Tensor, inputs: Dict[str, torch.Tensor], 
                use_all_cores: bool = False, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the meta-orchestrator.
        
        Args:
            features: [batch_size, input_dim] - features for core selection
            inputs: inputs for the cores
            use_all_cores: if True, execute all cores and combine results
            temperature: temperature for core selection
            
        Returns:
            output_dict: dictionary containing:
                - selected_core: name of selected core
                - core_outputs: outputs from cores
                - core_probs: selection probabilities
                - cost_estimates: cost estimates
                - integrated_output: combined output
        """
        batch_size = features.shape[0]
        
        # Select core
        core_probs, cost_estimates = self.select_core(features, temperature)
        
        if use_all_cores:
            # Execute all cores
            all_outputs = {}
            core_outputs = []
            
            for core_name in self.core_names:
                try:
                    core_output = self.execute_core(core_name, inputs)
                    all_outputs[core_name] = core_output
                    
                    # Extract main output and project to common dimension
                    if 'output' in core_output:
                        main_output = core_output['output']
                    elif 'updated_grid' in core_output:
                        main_output = core_output['updated_grid']
                    else:
                        # Use first tensor output
                        main_output = next(iter(core_output.values()))
                    
                    # Project to common dimension
                    if len(main_output.shape) == 4:  # [batch_size, grid_size, grid_size, num_colors]
                        main_output = main_output.view(batch_size, -1)
                    elif len(main_output.shape) == 3:  # [batch_size, seq_len, dim]
                        main_output = main_output.view(batch_size, -1)
                    
                    projected_output = self.core_output_projectors[core_name](main_output)
                    core_outputs.append(projected_output)
                    
                except Exception as e:
                    print(f"Error executing core {core_name}: {e}")
                    # Use zero output for failed cores
                    zero_output = torch.zeros(batch_size, self.input_dim, device=features.device)
                    core_outputs.append(zero_output)
                    all_outputs[core_name] = {'error': str(e)}
            
            # Stack all outputs
            core_outputs_tensor = torch.stack(core_outputs, dim=1)  # [batch_size, num_cores, input_dim]
            
            # Weight by selection probabilities
            weighted_outputs = core_outputs_tensor * core_probs.unsqueeze(-1)  # [batch_size, num_cores, input_dim]
            combined_output = torch.sum(weighted_outputs, dim=1)  # [batch_size, input_dim]
            
            # Integrate with original features
            integration_input = torch.cat([features] + core_outputs, dim=-1)  # [batch_size, input_dim * (num_cores + 1)]
            integrated_output = self.integration_net(integration_input)
            
            selected_core = None
            
        else:
            # Select single core
            core_indices = torch.argmax(core_probs, dim=-1)  # [batch_size]
            selected_core_name = self.core_names[core_indices[0].item()]
            
            # Execute selected core
            core_output = self.execute_core(selected_core_name, inputs)
            
            # Extract main output
            if 'output' in core_output:
                main_output = core_output['output']
            elif 'updated_grid' in core_output:
                main_output = core_output['updated_grid']
            else:
                main_output = next(iter(core_output.values()))
            
            # Project to common dimension
            if len(main_output.shape) == 4:
                main_output = main_output.view(batch_size, -1)
            elif len(main_output.shape) == 3:
                main_output = main_output.view(batch_size, -1)
            
            projected_output = self.core_output_projectors[selected_core_name](main_output)
            
            # Integrate with original features
            integration_input = torch.cat([features, projected_output], dim=-1)
            integrated_output = self.integration_net(integration_input)
            
            all_outputs = {selected_core_name: core_output}
            selected_core = selected_core_name
        
        return {
            'selected_core': selected_core,
            'core_outputs': all_outputs,
            'core_probs': core_probs,
            'cost_estimates': cost_estimates,
            'integrated_output': integrated_output
        }
    
    def update_core_stats(self, core_name: str, success: bool):
        """
        Update core usage and success statistics.
        
        Args:
            core_name: name of the core
            success: whether the core execution was successful
        """
        if core_name in self.core_names:
            core_idx = self.core_names.index(core_name)
            self.core_usage_count[core_idx] += 1
            if success:
                self.core_success_count[core_idx] += 1
    
    def get_core_stats(self) -> Dict[str, Dict[str, float]]:
        """
        Get core usage and success statistics.
        
        Returns:
            stats: dictionary with core statistics
        """
        stats = {}
        for i, core_name in enumerate(self.core_names):
            usage_count = self.core_usage_count[i].item()
            success_count = self.core_success_count[i].item()
            success_rate = success_count / max(usage_count, 1)
            
            stats[core_name] = {
                'usage_count': usage_count,
                'success_count': success_count,
                'success_rate': success_rate
            }
        
        return stats


class AdaptiveMetaOrchestrator(MetaOrchestrator):
    """
    Adaptive meta-orchestrator that learns from core performance and adjusts selection strategy.
    """
    
    def __init__(self, input_dim: int, core_configs: Dict[str, Dict], hidden_dim: int = 128):
        super().__init__(input_dim, core_configs, hidden_dim)
        
        # Performance tracking
        self.core_performance = nn.Parameter(torch.ones(self.num_cores) * 0.5)  # Initial performance estimate
        
        # Adaptive selection network
        self.adaptive_selector = nn.Sequential(
            nn.Linear(input_dim + self.num_cores, hidden_dim),  # + num_cores for performance history
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_cores)
        )
        
        # Performance update rate
        self.performance_lr = 0.01
        
    def select_core_adaptive(self, features: torch.Tensor, temperature: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select core using adaptive strategy based on performance history.
        
        Args:
            features: [batch_size, input_dim] - input features
            temperature: temperature for softmax
            
        Returns:
            core_probs: [batch_size, num_cores] - core selection probabilities
            cost_estimates: [batch_size, num_cores] - cost estimates
        """
        batch_size = features.shape[0]
        
        # Expand performance history for batch
        performance_history = self.core_performance.unsqueeze(0).expand(batch_size, -1)
        
        # Combine features with performance history
        combined_features = torch.cat([features, performance_history], dim=-1)
        
        # Get adaptive selection logits
        adaptive_logits = self.adaptive_selector(combined_features)
        
        # Combine with base selector
        base_probs, cost_estimates = self.core_selector(features)
        base_logits = torch.log(base_probs + 1e-8)
        
        # Weighted combination
        combined_logits = 0.7 * adaptive_logits + 0.3 * base_logits
        
        # Apply temperature
        if temperature != 1.0:
            combined_logits = combined_logits / temperature
        
        core_probs = F.softmax(combined_logits, dim=-1)
        
        return core_probs, cost_estimates
    
    def update_performance(self, core_name: str, reward: float):
        """
        Update core performance estimate.
        
        Args:
            core_name: name of the core
            reward: performance reward (higher is better)
        """
        if core_name in self.core_names:
            core_idx = self.core_names.index(core_name)
            current_perf = self.core_performance[core_idx]
            
            # Exponential moving average
            new_perf = (1 - self.performance_lr) * current_perf + self.performance_lr * reward
            
            # Update parameter
            with torch.no_grad():
                self.core_performance[core_idx] = new_perf
    
    def forward(self, features: torch.Tensor, inputs: Dict[str, torch.Tensor], 
                use_all_cores: bool = False, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        Forward pass with adaptive core selection.
        """
        # Use adaptive selection
        core_probs, cost_estimates = self.select_core_adaptive(features, temperature)
        
        # Rest of the forward pass is the same as parent
        return super().forward(features, inputs, use_all_cores, temperature)
