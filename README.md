# CS282 HW10 Refactor

Refactoring selected deep learning demos to improve code quality while preserving teaching value. Updates focus on Pythonic style, type hints, docstrings, and lightweight documentation.

## Repository Structure
- `early_exit/`: Early-exit architectures and notebooks
	- `architectures.py`: PyTorch models with type hints and docstrings
	- `README.md`: Model summaries, usage snippets, and references
	- `early_exit.ipynb`, `example_difficulty.ipynb`: notebooks demonstrating early-exit concepts
	- `data.npy`, `test_data.npy`: example datasets
- `hand_transformer/`: Transformer-related notebook (`q_hand_transformer.ipynb`)
- `summarize/`: Summarization notebook (`q_summarize_part_1.ipynb`)
- `main.py`: Optional entry point (if used in class demos)
- `pyproject.toml`: Project configuration (initialized with `uv`)

## What Was Refactored
- Added explicit type hints and concise docstrings to `early_exit/architectures.py`.
- Documented expected input/output shapes for each model.
- Clarified early-exit interface and entropy threshold behavior.
- Added `early_exit/README.md` with quick usage examples and references.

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

## Style & Engineering References
- PEP 8 — Style Guide for Python Code
- PEP 257 — Docstring Conventions
- PEP 484 — Type Hints
- PyTorch `nn.Module` docs

See `early_exit/README.md` for details and citations.
