import torch
import numpy as np
import random
#import os
#os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA starts; required by the line at the end of set_seed

SEED = 42

'''def set_seed(SEED = 42):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False         # convolutions in full 32-bit precision
    torch.set_float32_matmul_precision("highest")   # linear layers in full 32-bit precision (already the default)
    torch.use_deterministic_algorithms(True)        # any GPU operation that can't repeat exactly raises an error
SEED = 42'''

def set_seed(SEED = 42):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False

def set_device():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device != "cpu":
        torch.cuda.set_device(device)
    return torch.device(device)
