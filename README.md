# CS282 HW10

## Repository Structure
- `early_exit/`: Early-exit architectures and notebooks
	- `architectures.py`: PyTorch models with type hints and docstrings
	- `early_exit.ipynb`, `example_difficulty.ipynb`: notebooks demonstrating early-exit concepts
	- `data.npy`, `test_data.npy`: example datasets
- `hand_transformer/`: Transformer-related notebook (`q_hand_transformer.ipynb`)
- `summarize/`: Summarization notebook (`q_summarize_part_1.ipynb`)
- `main.py`: Optional entry point (if used in class demos)
- `pyproject.toml`: Project configuration (initialized with `uv`)

## Usage
These demos are notebook-first. Open the notebooks in VS Code or Jupyter and run cells.

For quick Python usage of the models:

```python
import torch
from early_exit.architectures import BasicConvNet, ResNet18, MLP, EarlyExitResNet18

cnn = BasicConvNet()
x = torch.randn(4, 3, 32, 32)
logits = cnn(x)

r18 = ResNet18()
x2 = torch.randn(4, 3, 224, 224)
logits2 = r18(x2)

mlp = MLP(num_layers=5, size=1024, num_classes=10)
x3 = torch.randn(4, 3072)
logits3 = mlp(x3)

eer = EarlyExitResNet18()
x4 = torch.randn(4, 3, 32, 32)
out = eer(x4, entropy_tol=0.5, exit_early=True)
```

## Environment Setup (UV)
Use UV to create a clean, reproducible Python environment.

On macOS/Linux:

```sh
# Create and activate a virtual environment
uv venv
source .venv/bin/activate

# Install core packages
uv pip install torch torchvision numpy matplotlib jupyter
```

On Windows (PowerShell):

```ps1
# Create and activate a virtual environment
uv venv
.\.venv\Scripts\Activate.ps1

# Install core packages
uv pip install torch torchvision numpy matplotlib jupyter
```

Launch notebooks:

```sh
uv run python -m jupyter notebook
```

## Style
- PEP 8 — Style Guide for Python Code
- PEP 257 — Docstring Conventions
- PEP 484 — Type Hints
- PyTorch `nn.Module` docs