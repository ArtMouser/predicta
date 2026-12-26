"""
Model Manager Module
Static loading and management of PyTorch models for fast inference
"""

import torch
import numpy as np
from pathlib import Path
try:
    from .MultiLayerNN import MultiLayerNN
    from .saveLoadModel import modelInfo, loadModel
except ImportError:
    from MultiLayerNN import MultiLayerNN
    from saveLoadModel import modelInfo, loadModel


_NUMPY_BRIDGE_FIX_HINT = (
    'The installed NumPy is incompatible with the installed PyTorch build '
    '(e.g. NumPy 2.x with a PyTorch compiled against NumPy 1.x). '
    'Fix: run  pip install "numpy>=1.24,<2"  in the Python environment used by '
    'Predicta, then restart Rhino.'
)


def verify_numpy_bridge():
    """Verify torch<->numpy data exchange works.

    Loading model weights succeeds even when the bridge is broken, so this is
    the check that actually catches NumPy/PyTorch version mismatches.
    Raises RuntimeError with an actionable message on failure.
    """
    try:
        torch.zeros(1).numpy()
    except Exception as e:
        raise RuntimeError(
            'NumPy/PyTorch compatibility check failed '
            f'(numpy={getattr(np, "__version__", "?")}, '
            f'torch={getattr(torch, "__version__", "?")}): {e}. '
            + _NUMPY_BRIDGE_FIX_HINT
        ) from e


class ModelManager:
    """
    Singleton class for managing PyTorch models
    Pre-loads all models once and keeps them in memory
    """
    _instance = None
    _models = {}  # {model_path: loaded_model}
    _model_metadata = {}  # {model_path: {norm_params, architecture, etc}}
    _initialized = False
    _device = None
    
    def __new__(cls):
        """Singleton pattern - only one instance"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self, models_directory):
        """
        Load all .pth models into memory
        This is called once at plugin startup
        
        Args:
            models_directory: path to directory containing .pth files
        """
        if self._initialized:
            print("ModelManager already initialized")
            return
        
        # Fail fast at startup if torch<->numpy conversion is broken;
        # otherwise every prediction fails later with a cryptic error.
        verify_numpy_bridge()

        # Determine device (GPU if available, else CPU)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"ModelManager: Using device: {self._device}")
        
        models_path = Path(models_directory)
        if not models_path.exists():
            raise ValueError(f"Models directory not found: {models_directory}")
        
        # Find all .pth files
        model_files = list(models_path.glob("*.pth"))
        print(f"ModelManager: Found {len(model_files)} model files")
        
        if len(model_files) == 0:
            raise ValueError(f"No .pth files found in {models_directory}")
        
        # Load each model
        loaded_count = 0
        for model_path in model_files:
            try:
                self._load_single_model(str(model_path))
                loaded_count += 1
            except Exception as e:
                print(f"Warning: Failed to load model {model_path.name}: {e}")
                continue
        
        print(f"ModelManager: Successfully loaded {loaded_count}/{len(model_files)} models")
        self._initialized = True
    
    def _load_single_model(self, model_path):
        """
        Load a single model and store in cache
        
        Args:
            model_path: full path to .pth file
        """
        # Get model architecture info
        input_size, hidden_sizes, output_size, activation_fn, norm_params = modelInfo(model_path)
        
        # Create model instance
        model = MultiLayerNN(input_size, hidden_sizes, output_size, activation_fn)
        
        # Load weights
        loadModel(model, model_path)
        
        # Move to device and set to eval mode
        model.to(self._device)
        model.eval()
        
        # Store model and metadata
        self._models[model_path] = model
        self._model_metadata[model_path] = {
            'input_size': input_size,
            'hidden_sizes': hidden_sizes,
            'output_size': output_size,
            'activation_function': activation_fn,
            'normalization_params': norm_params
        }
    
    def predict(self, model_path, input_data):
        """
        Run inference with pre-loaded model
        
        Args:
            model_path: path to model file (key in cache)
            input_data: list or array of input features
            
        Returns:
            float: prediction value (denormalized)
        """
        if not self._initialized:
            raise RuntimeError("ModelManager not initialized. Call initialize() first.")
        
        if model_path not in self._models:
            raise ValueError(f"Model not found in cache: {model_path}")
        
        # Get normalization metadata
        metadata = self._model_metadata[model_path]
        norm_params = metadata.get('normalization_params')

        try:
            return self._predict_impl(model_path, input_data, norm_params)
        except RuntimeError as e:
            # torch raises "Numpy is not available" when its NumPy bridge
            # failed to initialize (version mismatch) - translate it into an
            # actionable message instead of letting the cryptic one propagate.
            if 'numpy is not available' in str(e).lower():
                raise RuntimeError(f'{e}. {_NUMPY_BRIDGE_FIX_HINT}') from e
            raise

    def _predict_impl(self, model_path, input_data, norm_params):
        """Actual prediction logic; predict() wraps it for error translation."""
        model = self._models[model_path]

        # Convert input to numpy array if needed
        if isinstance(input_data, list):
            input_data = np.array(input_data, dtype=np.float32)
        
        # Normalize input if normalization params exist
        if norm_params and 'x_mean' in norm_params and 'x_std' in norm_params:
            x_mean = norm_params['x_mean']
            x_std = norm_params['x_std']
            
            # Convert tensors to numpy if needed
            if torch.is_tensor(x_mean):
                x_mean = x_mean.cpu().numpy()
            if torch.is_tensor(x_std):
                x_std = x_std.cpu().numpy()
            
            # Normalize: (x - mean) / std
            x_std_safe = np.where(x_std == 0, 1, x_std)  # Avoid division by zero
            input_data = (input_data - x_mean) / x_std_safe
        else:
            print(f"[ModelManager] WARNING: No input normalization params!")
        
        # Convert to tensor
        input_tensor = torch.tensor(input_data, device=self._device, dtype=torch.float32)
        
        # Ensure correct shape (batch dimension)
        if input_tensor.dim() == 1:
            input_tensor = input_tensor.unsqueeze(0)
        
        # Run inference
        with torch.no_grad():
            output = model(input_tensor)
        
        # Convert to numpy
        output_value = output.cpu().numpy()[0, 0]
        
        # Denormalize output if normalization params exist
        if norm_params and 'y_mean' in norm_params and 'y_std' in norm_params:
            y_mean = norm_params['y_mean']
            y_std = norm_params['y_std']
            
            # Convert tensors to scalar if needed
            if torch.is_tensor(y_mean):
                y_mean = y_mean.cpu().item()
            if torch.is_tensor(y_std):
                y_std = y_std.cpu().item()
            
            # Denormalize: y * std + mean
            y_std_safe = y_std if y_std != 0 else 1
            output_value = output_value * y_std_safe + y_mean
            print(f"[ModelManager] Model output: {output_value:.2f}")
        else:
            print(f"[ModelManager] WARNING: No output normalization params!")
        
        return float(output_value)
    
    def normalize_input(self, data, norm_params):
        """
        Apply input normalization
        
        Args:
            data: numpy array of input features
            norm_params: dict with 'mean' and 'std' arrays
            
        Returns:
            normalized data
        """
        mean = np.array(norm_params['mean'])
        std = np.array(norm_params['std'])
        
        # Avoid division by zero
        std = np.where(std == 0, 1, std)
        
        normalized = (data - mean) / std
        return normalized
    
    def denormalize_output(self, data, norm_params):
        """
        Reverse output normalization
        
        Args:
            data: scalar or array
            norm_params: dict with 'mean' and 'std'
            
        Returns:
            denormalized data
        """
        mean = norm_params['mean']
        std = norm_params['std']
        
        # Avoid issues with zero std
        if std == 0:
            std = 1
        
        denormalized = data * std + mean
        return denormalized
    
    def get_model_info(self, model_path):
        """
        Get metadata for a loaded model
        
        Args:
            model_path: path to model file
            
        Returns:
            dict: model metadata
        """
        if model_path not in self._model_metadata:
            return None
        return self._model_metadata[model_path]
    
    def is_initialized(self):
        """Check if manager is initialized"""
        return self._initialized
    
    def get_device(self):
        """Get the device being used (cuda or cpu)"""
        return self._device
    
    def list_loaded_models(self):
        """
        Get list of loaded model paths
        
        Returns:
            list: paths of loaded models
        """
        return list(self._models.keys())


# Global instance (singleton)
_model_manager_instance = None


def get_model_manager():
    """
    Get the global ModelManager instance
    
    Returns:
        ModelManager: singleton instance
    """
    global _model_manager_instance
    if _model_manager_instance is None:
        _model_manager_instance = ModelManager()
    return _model_manager_instance

