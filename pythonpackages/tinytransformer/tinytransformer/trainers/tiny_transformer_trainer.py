import logging
from hashlib import md5
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from tinytransformer.models.tiny_transformer import TinyTransformer
from torch import Tensor
from torch import device as _device
from torch import load, save
from torch.cuda import is_available
from torch.nn import CrossEntropyLoss
from torch.nn.modules.loss import _Loss
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO)
logger: logging.Logger = logging.getLogger(__name__)

MODEL_FILE_NAME: str = "model.pth"


class TinyTransformerTrainer:
    """Trainer for the TinyTransformer model."""

    def __init__(
        self,
        optimizer: Optimizer = Adam,
        loss: _Loss = CrossEntropyLoss,
        vocab_size: int = 0,
        d_model: int = 32,
        max_len: int = 100,
        num_heads: int = 2,
        dim_ff: int = 64,
        num_layers: int = 1,
        epochs: int = 5,
        learning_rate: float = 1e-4,
        output: Optional[str] = None,
    ) -> None:
        self.optimizer = optimizer
        self.loss = loss
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.num_heads = num_heads
        self.dim_ff = dim_ff
        self.num_layers = num_layers
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.output = Path(output) / str(self.__hash__()) if output else None

    def __hash__(self) -> int:
        """Returns a hash of the trainer configuration."""
        config: Dict[str, Any] = {
            "optimizer": self.optimizer.__name__,
            "loss": self.loss.__name__,
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "max_len": self.max_len,
            "num_heads": self.num_heads,
            "dim_ff": self.dim_ff,
            "num_layers": self.num_layers,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
        }
        return int(md5(str(config).encode()).hexdigest(), 16)

    def train(self, dataset: DataLoader) -> TinyTransformer:
        """Trains the TinyTransformer model on the provided dataset."""
        self._create_output_dir()
        pretrained: Optional[TinyTransformer] = self.load(self.output) if self.output else None
        if pretrained is not None:
            logger.info(f"Loading pretrained model from {self.output}")
            return pretrained
        model: TinyTransformer = self._create_model()
        self.losses: list[float] = list(self._train(model, dataset))
        self._save(model)
        return model

    def _create_output_dir(self) -> None:
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=True)

    def _create_model(self) -> TinyTransformer:
        return TinyTransformer(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            max_len=self.max_len,
            num_heads=self.num_heads,
            dim_ff=self.dim_ff,
            num_layers=self.num_layers,
        )

    def _train(self, model: TinyTransformer, dataset: DataLoader) -> Iterator[float]:
        """Trains the TinyTransformer model on the provided dataset."""
        device: _device = _device("cuda" if is_available() else "cpu")
        model.to(device)
        optimizer: Optimizer = self.optimizer(model.parameters(), lr=self.learning_rate)
        criterion: _Loss = self.loss()
        logger.info(f"Training on {device} with {len(dataset)} batches")
        for epoch in range(self.epochs):
            model.train()
            total_loss: float = 0.0
            for batch_x, batch_y in dataset:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits: Tensor = model(batch_x)
                loss: Tensor = criterion(logits.view(-1, logits.size(-1)), batch_y.view(-1))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
            avg: float = total_loss / len(dataset)
            logger.info(f"Epoch {epoch + 1}/{self.epochs}, Loss: {avg:.4f}")
            self._save(model, epoch + 1)
            yield avg

    def _save(self, model: TinyTransformer, epoch: Optional[int] = None) -> None:
        if self.output:
            name: str = f"model_epoch_{epoch}.pth" if epoch is not None else MODEL_FILE_NAME
            file: Path = self.output / name
            model.save_path = str(file)
            save(model.to_dict(), file)

    @classmethod
    def load(cls, path: str) -> Optional[TinyTransformer]:
        file: Path = Path(path) / MODEL_FILE_NAME
        if not file.exists():
            logger.error(f"Model file {file} does not exist.")
            return None
        checkpoint: Dict[str, Any] = load(file)
        model: TinyTransformer = TinyTransformer(**checkpoint["architecture"])
        model.load_state_dict(checkpoint["state_dict"])
        device: _device = _device("cuda" if is_available() else "cpu")
        model.to(device)
        return model
