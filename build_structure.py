from pathlib import Path

PROJECT_NAME = "moe_rgcn_dfcreg"

paths = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",

    "configs/default.yaml",
    "configs/data_schema.md",
    "configs/ablations/no_node_feats.yaml",
    "configs/ablations/no_edge_stats.yaml",
    "configs/ablations/no_entropy.yaml",
    "configs/ablations/bigger_model.yaml",

    "data/raw",
    "data/processed",

    f"src/{PROJECT_NAME}/__init__.py",
    f"src/{PROJECT_NAME}/config.py",
    f"src/{PROJECT_NAME}/seed.py",
    f"src/{PROJECT_NAME}/io.py",

    f"src/{PROJECT_NAME}/parsing/__init__.py",
    f"src/{PROJECT_NAME}/parsing/edge_columns.py",
    f"src/{PROJECT_NAME}/parsing/region_index.py",

    f"src/{PROJECT_NAME}/features/__init__.py",
    f"src/{PROJECT_NAME}/features/edge_features.py",
    f"src/{PROJECT_NAME}/features/node_features.py",

    f"src/{PROJECT_NAME}/data/__init__.py",
    f"src/{PROJECT_NAME}/data/dataset.py",
    f"src/{PROJECT_NAME}/data/splits.py",
    f"src/{PROJECT_NAME}/data/scalers.py",

    f"src/{PROJECT_NAME}/models/__init__.py",
    f"src/{PROJECT_NAME}/models/moe_rgcn_layer.py",
    f"src/{PROJECT_NAME}/models/regressor.py",

    f"src/{PROJECT_NAME}/train/__init__.py",
    f"src/{PROJECT_NAME}/train/losses.py",
    f"src/{PROJECT_NAME}/train/engine.py",
    f"src/{PROJECT_NAME}/train/metrics.py",

    f"src/{PROJECT_NAME}/analysis/__init__.py",
    f"src/{PROJECT_NAME}/analysis/routing.py",

    f"src/{PROJECT_NAME}/cli/__init__.py",
    f"src/{PROJECT_NAME}/cli/run_train.py",

    "scripts/run_default.sh",
    "scripts/run_sweep.sh",
]

for p in paths:
    path = Path(p)
    if p.endswith("/") or path.suffix == "":
        path.mkdir(parents=True, exist_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)

print("Project structure created successfully.")
