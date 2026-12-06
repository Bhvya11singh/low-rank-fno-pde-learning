
from neuralop.models import FNO, TFNO


def build_model(model_name: str, grid_size: int, rank: float = 0.05):
    """
    Build a 2D FNO or Tucker-factorized TFNO.

    Input:  (batch, height, width, 3)
    Output: (batch, height, width, 1)

    Three input channels:
        1. Permeability
        2. x-coordinate
        3. y-coordinate
    """

    common = dict(
        n_modes=(8, 8),
        hidden_channels=32,
        in_channels=3,
        out_channels=1,
        n_layers=4,
        positional_embedding=None,
    )

    name = model_name.lower()

    if name == "fno":
        return FNO(**common)

    elif name == "tfno":
        return TFNO(
            **common,
            factorization="Tucker",
            implementation="factorized",
            rank=rank,
        )

    raise ValueError("model_name must be 'fno' or 'tfno'")
