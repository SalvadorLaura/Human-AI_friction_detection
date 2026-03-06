# MAIN Audit Facts

Branch: `main`  
HEAD: `e9f4f73`

## Remotes

```text
origin	https://github.com/SalvadorLaura/Human-AI_friction_detection (fetch)
origin	https://github.com/SalvadorLaura/Human-AI_friction_detection (push)
```

## Working tree status

```text
?? predict
?? scripts/
```

## Python static compile

```text
OK (no output)
```

## Entrypoints detected (python files with __main__)

- `data_factory.py`
- `data_preprocessing.py`
- `dataset_splitter.py`
- `friction_model.py`
- `main_pipeline.py`
- `run_experiment.py`
- `scripts/audit_main_facts.py`

## File inventory (facts only)

| file | kind | size | has __main__ | signals |
|---|---:|---:|---:|---|
| `.aider.chat.history.md` | md | 0.2KB |  |  |
| `.aider.input.history` | history | 0.0KB |  |  |
| `.gitignore` | file | 146B |  |  |
| `2512056 emo_woz_normalized_v3 (1).jsonl` | jsonl | 0.0MB |  |  |
| `260122_rubrics_all.json` | json | 0.0KB |  |  |
| `260208_synthetic_norm_conv.jsonl` | jsonl | 0.2KB |  |  |
| `EXPL_Creacion_json_rubros.ipynb` | ipynb | 0.0KB |  |  |
| `EXPL_No_friction_split.ipynb` | ipynb | 0.0KB |  |  |
| `EXPL_QC_docs_para_pipe.ipynb` | ipynb | 0.1KB |  |  |
| `EXPL_Split_normalized_EmoWOZ.ipynb` | ipynb | 0.0KB |  |  |
| `EXPL_emotions_dist.ipynb` | ipynb | 0.0KB |  |  |
| `EXPL_prepare_emowoz_eval.ipynb` | ipynb | 0.0KB |  |  |
| `README.md` | md | 0.0KB |  |  |
| `USED_1_Normalizador_conv_completa.ipynb` | ipynb | 0.0KB |  |  |
| `USED_2_Split_train_eval.ipynb` | ipynb | 0.0KB |  |  |
| `USED_3_Statistics_and_balanced_split.ipynb` | ipynb | 0.0KB |  |  |
| `USED_4_Generar_eval_blind.ipynb` | ipynb | 0.0KB |  |  |
| `USED_5_comparación_eval_con_blind.ipynb` | ipynb | 0.0KB |  |  |
| `USED_6_Eval_blindv2.ipynb` | ipynb | 0.0KB |  |  |
| `USED_7_Cross_encoderv2.ipynb` | ipynb | 0.1KB |  |  |
| `config.json` | json | 521B |  |  |
| `data_factory.py` | py | 0.0KB | yes | PANDAS, JSONL |
| `data_preprocessing.py` | py | 0.0KB | yes | SKLEARN, PANDAS, JSONL |
| `dataset_final_tfm.jsonl` | jsonl | 0.0MB |  |  |
| `dataset_splitter.py` | py | 0.0KB | yes | SKLEARN, PANDAS, JSONL |
| `emowoz-dialmage.json` | json | 0.0MB |  |  |
| `experiment_20260208_190119/data/preprocessing_stats.json` | json | 117B |  |  |
| `experiment_20260208_190119/data/test.jsonl` | jsonl | 0.5KB |  |  |
| `experiment_20260208_190119/data/train.jsonl` | jsonl | 0.0MB |  |  |
| `experiment_20260208_190119/data/val.jsonl` | jsonl | 0.5KB |  |  |
| `experiment_20260208_191438/data/preprocessing_stats.json` | json | 206B |  |  |
| `experiment_20260208_191438/data/test.jsonl` | jsonl | 0.5KB |  |  |
| `experiment_20260208_191438/data/train.jsonl` | jsonl | 0.0MB |  |  |
| `experiment_20260208_191438/data/val.jsonl` | jsonl | 0.5KB |  |  |
| `experiment_20260208_192517/data/preprocessing_stats.json` | json | 206B |  |  |
| `experiment_20260208_192517/data/test.jsonl` | jsonl | 0.5KB |  |  |
| `experiment_20260208_192517/data/train.jsonl` | jsonl | 0.0MB |  |  |
| `experiment_20260208_192517/data/val.jsonl` | jsonl | 0.5KB |  |  |
| `friction_model.py` | py | 0.0KB | yes | TRANSFORMERS/HF, TORCH, SKLEARN, PANDAS, JSONL |
| `main_pipeline.py` | py | 0.0KB | yes | ARGPARSE, PANDAS |
| `pipeline.log` | log | 0B |  |  |
| `predict` | file | 0B |  |  |
| `run_experiment.py` | py | 0.0KB | yes |  |
| `scripts/audit_main_facts.py` | py | 0.0KB | yes | ARGPARSE, CLICK, TYPER, TRANSFORMERS/HF, TORCH, SKLEARN, PANDAS, JSONL, COLAB_PATH, CODESPACE_PATH |
| `test_dataset.jsonl` | jsonl | 0.0MB |  |  |
| `threshold` | file | 0B |  |  |
| `train_dataset.jsonl` | jsonl | 0.0MB |  |  |
| `utils/__init__.py` | py | 109B |  |  |
| `utils/json_utils.py` | py | 0.0KB |  | PANDAS |
| `val_dataset.jsonl` | jsonl | 0.0MB |  |  |

## Entrypoint details (imports + defs/classes)

### `data_factory.py`

**Top imports (first 80):**

```text
import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
```

**Top defs/classes (first 80):**

```text
def clean_value_for_json
def main
class DataFactory
```

### `data_preprocessing.py`

**Top imports (first 80):**

```text
import os
import json
import hashlib
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import logging
```

**Top defs/classes (first 80):**

```text
def main
class EmoWOZPreprocessor
```

### `dataset_splitter.py`

**Top imports (first 80):**

```text
import pandas as pd
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
from collections import Counter
```

**Top defs/classes (first 80):**

```text
def main
class DatasetSplitter
```

### `friction_model.py`

**Top imports (first 80):**

```text
import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from transformers import (
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import logging
from utils.json_utils import to_jsonable, safe_json_dump
import joblib
import joblib
```

**Top defs/classes (first 80):**

```text
def main
class ModelConfig
class TextAutoencoder
class FrictionAutoencoderDetector
```

### `main_pipeline.py`

**Top imports (first 80):**

```text
import os
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from data_preprocessing import EmoWOZPreprocessor
from friction_model import FrictionAutoencoderDetector, ModelConfig
from utils.json_utils import to_jsonable, safe_json_dump
import pandas as pd
import pandas as pd
```

**Top defs/classes (first 80):**

```text
def main
class FrictionDetectionPipeline
```

### `run_experiment.py`

**Top imports (first 80):**

```text
import sys
import os
from main_pipeline import FrictionDetectionPipeline
```

**Top defs/classes (first 80):**

```text
def run_quick_experiment
```

### `scripts/audit_main_facts.py`

**Top imports (first 80):**

```text
from __future__ import annotations
import re
import json
import subprocess
from pathlib import Path
from typing import List, Tuple
```

**Top defs/classes (first 80):**

```text
def sh
def rel
def list_files
def read_text
def fmt_size
def detect_entrypoint
def extract_imports
def extract_defs
def grep_signals
def main
```

