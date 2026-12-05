#!/bin/bash
# Prepara la máquina de vast.ai (imagen pytorch/pytorch con CUDA). Correr en la carpeta de trabajo (/root/dl).
set -e
pip install -q "tabicl==2.2.0" pytabkit scikit-learn pandas pyarrow 2>&1 | tail -2
python - <<'EOF'
import torch, numpy as np
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0),
      '| VRAM %.0f GB' % (torch.cuda.get_device_properties(0).total_memory / 2**30))
from tabicl import TabICLClassifier   # baja el checkpoint de TabICL una vez
rng = np.random.RandomState(0); Xp = rng.rand(200, 5).astype('float32'); yp = (Xp[:, 0] > .5).astype(int)
print('tabicl ok', TabICLClassifier(n_estimators=1, device='cuda').fit(Xp, yp).predict_proba(Xp[:3])[:, 1])
import pytabkit; print('pytabkit ok')
EOF
