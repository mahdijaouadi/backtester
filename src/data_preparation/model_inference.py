"""Model inference wrapper for the trained MultiStreamLSTM model."""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional
from pathlib import Path
import numpy as np


class MultiStreamLSTM(nn.Module):
    """
    Multi-stream LSTM model (replicated from training code).
    
    This class must match the architecture in model_code/training/model.py
    """
    
    def __init__(
        self,
        td_input_size: int = 5,
        tm_input_size: int = 1,
        spy_input_size: int = 2,
        static_input_size: int = 0,
        td_hidden_size: int = 64,
        tm_hidden_size: int = 16,
        spy_hidden_size: int = 32,
        td_num_layers: int = 1,
        tm_num_layers: int = 1,
        spy_num_layers: int = 1,
        mlp_hidden_sizes: Optional[list] = None,
        dropout: float = 0.1,
        use_gru: bool = False
    ):
        super().__init__()
        
        if mlp_hidden_sizes is None:
            mlp_hidden_sizes = [64, 32]
        
        # Select RNN cell type
        rnn_class = nn.GRU if use_gru else nn.LSTM
        
        # Ticker daily encoder
        self.td_lstm = rnn_class(
            input_size=td_input_size,
            hidden_size=td_hidden_size,
            num_layers=td_num_layers,
            batch_first=True,
            dropout=0.0 if td_num_layers == 1 else dropout
        )
        
        # Ticker monthly encoder
        self.tm_lstm = rnn_class(
            input_size=tm_input_size,
            hidden_size=tm_hidden_size,
            num_layers=tm_num_layers,
            batch_first=True,
            dropout=0.0 if tm_num_layers == 1 else dropout
        )
        
        # SPY daily encoder
        self.spy_lstm = rnn_class(
            input_size=spy_input_size,
            hidden_size=spy_hidden_size,
            num_layers=spy_num_layers,
            batch_first=True,
            dropout=0.0 if spy_num_layers == 1 else dropout
        )
        
        # Compute concatenated feature size
        concat_size = (
            td_hidden_size +
            tm_hidden_size +
            spy_hidden_size +
            static_input_size
        )
        
        # Build MLP head
        mlp_layers = []
        in_features = concat_size
        
        for hidden_size in mlp_hidden_sizes:
            mlp_layers.extend([
                nn.Linear(in_features, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_features = hidden_size
        
        # Final output layer
        mlp_layers.append(nn.Linear(in_features, 1))
        
        self.mlp = nn.Sequential(*mlp_layers)
    
    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass through the model."""
        # Process ticker daily stream
        x_td = batch["X_ticker_daily"]  # (B, T_td, F_td)
        td_out, td_hidden = self.td_lstm(x_td)
        
        # Extract final hidden state
        if isinstance(self.td_lstm, nn.LSTM):
            h_td = td_hidden[0][-1]  # (B, H)
        else:
            h_td = td_hidden[-1]  # (B, H)
        
        # Process ticker monthly stream
        x_tm = batch["X_ticker_monthly"]  # (B, T_tm, F_tm)
        tm_out, tm_hidden = self.tm_lstm(x_tm)
        
        if isinstance(self.tm_lstm, nn.LSTM):
            h_tm = tm_hidden[0][-1]
        else:
            h_tm = tm_hidden[-1]
        
        # Process SPY daily stream
        x_spy = batch["X_spy_daily"]  # (B, T_spy, F_spy)
        spy_out, spy_hidden = self.spy_lstm(x_spy)
        
        if isinstance(self.spy_lstm, nn.LSTM):
            h_spy = spy_hidden[0][-1]
        else:
            h_spy = spy_hidden[-1]
        
        # Concatenate all representations
        features = [h_td, h_tm, h_spy]
        
        # Add static features if present
        if "X_static" in batch:
            features.append(batch["X_static"])
        
        concat = torch.cat(features, dim=-1)  # (B, concat_size)
        
        # Pass through MLP head
        y_pred = self.mlp(concat)  # (B, 1)
        y_pred = y_pred.squeeze(-1)  # (B,)
        
        return y_pred


class ModelInference:
    """
    Wrapper for loading and running inference with the trained model.
    """
    
    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None
    ):
        """
        Initialize model inference.
        
        Args:
            model_path: Path to the trained model (.pt file)
            device: Device to use ('cuda', 'cpu', or None for auto)
        """
        self.model_path = Path(model_path)
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Determine device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Using device: {self.device}")
    
    def _load_model(self) -> MultiStreamLSTM:
        """Load the trained model from disk."""
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        
        # Create model with default config matching training
        model = MultiStreamLSTM(
            td_input_size=5,
            tm_input_size=1,
            spy_input_size=2,
            td_num_layers= 1*2,
            tm_num_layers= 1,
            spy_num_layers= 2,
            static_input_size=0,
            td_hidden_size=64,
            tm_hidden_size=16,
            spy_hidden_size=16,
            mlp_hidden_sizes=[64]*2,
            dropout=0.1,
            use_gru=False,
        )
        
        # Load state dict
        model.load_state_dict(state_dict)
        model.to(self.device)
        
        return model
    
    def predict(self, model_input: Dict[str, Any]) -> float:
        """
        Run inference on a single sample.
        
        Args:
            model_input: Dictionary with keys:
                - 'X_ticker_daily': numpy array (200, 5)
                - 'X_ticker_monthly': numpy array (36, 1)
                - 'X_spy_daily': numpy array (200, 2)
        
        Returns:
            Prediction score (float)
        """
        with torch.no_grad():
            # Convert to tensors
            batch = {
                'X_ticker_daily': torch.from_numpy(model_input['X_ticker_daily']).float().unsqueeze(0),
                'X_ticker_monthly': torch.from_numpy(model_input['X_ticker_monthly']).float().unsqueeze(0),
                'X_spy_daily': torch.from_numpy(model_input['X_spy_daily']).float().unsqueeze(0)
            }
            
            # Move to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Run inference
            prediction = self.model(batch)
            
            # Convert to numpy
            score = prediction.cpu().item()
        
        return score
    
    def predict_batch(self, model_inputs: list) -> np.ndarray:
        """
        Run inference on a batch of samples.
        
        Args:
            model_inputs: List of model input dictionaries
            
        Returns:
            Array of predictions
        """
        with torch.no_grad():
            # Stack into batches
            batch = {
                'X_ticker_daily': torch.from_numpy(
                    np.stack([inp['X_ticker_daily'] for inp in model_inputs])
                ).float(),
                'X_ticker_monthly': torch.from_numpy(
                    np.stack([inp['X_ticker_monthly'] for inp in model_inputs])
                ).float(),
                'X_spy_daily': torch.from_numpy(
                    np.stack([inp['X_spy_daily'] for inp in model_inputs])
                ).float()
            }
            
            # Move to device
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # Run inference
            predictions = self.model(batch)
            
            # Convert to numpy
            scores = predictions.cpu().numpy()
        
        return scores
