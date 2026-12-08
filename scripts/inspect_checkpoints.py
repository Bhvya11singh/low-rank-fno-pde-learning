
from pathlib import Path
import torch

root = Path("runs")

for path in root.rglob("*.pt"):
    print("\n" + "=" * 60)
    print("Checkpoint:", path)

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        if isinstance(checkpoint, dict):
            for key, value in checkpoint.items():
                if key != "model_state":
                    print(f"{key}: {value}")

            if "model_state" in checkpoint:
                print("Model state entries:", len(checkpoint["model_state"]))
        else:
            print("Checkpoint type:", type(checkpoint))

    except Exception as error:
        print("Could not inspect:", error)
