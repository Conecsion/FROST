my_project/
├── pyproject.toml
├── README.md
├── .gitignore

├── src/
│   └── my_project/              # ← 唯一的 Python package
│       ├── __init__.py
│       │
│       ├── models/              # 模型定义（不含训练）
│       │   ├── __init__.py
│       │   ├── model_a.py
│       │   ├── model_b.py
│       │   └── registry.py      # 可选：模型注册
│       │
│       ├── ops/                 # 数学/几何操作（rotate3D, shift3D）
│       │   ├── __init__.py
│       │   ├── rotate3d.py
│       │   └── shift3d.py
│       │
│       ├── data/                # Dataset / DataLoader
│       │   ├── __init__.py
│       │   ├── dataset_a.py
│       │   └── transforms.py
│       │
│       ├── losses/
│       │   ├── __init__.py
│       │   └── mse.py
│       │
│       ├── utils/               # 杂项工具（logging, io, seed）
│       │   ├── __init__.py
│       │   ├── logging.py
│       │   ├── seed.py
│       │   └── distributed.py
│       │
│       └── config/
│           ├── __init__.py
│           └── default.py
│
├── scripts/                     # 所有可执行入口
│   ├── train_a.py
│   ├── train_b.py
│   ├── eval.py
│   └── infer.py
│
├── configs/                     # YAML / JSON 配置
│   ├── deepspeed/
│   │   ├── ds_fp16.json
│   │   └── ds_bf16_zero2.json
│   ├── model_a.yaml
│   └── model_b.yaml
│
├── tests/
│   ├── test_rotate3d.py
│   └── test_model_a.py
│
└── tools/                       # 一次性脚本（数据准备等）
    ├── prepare_data.py
    └── inspect_checkpoint.py
