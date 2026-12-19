from pathlib import Path

# --- Paths ---
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" 
RESULTS_DIR = ROOT / "results"

# --- MNIST normalization ---
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# --- Setups ---
SETUPS = ["single", "ps_sync", "ps_async", "allreduce", "builtin_allreduce", "ddp"] 
WORKERS = 1

# --- Model ---
INPUT_SIZE = 28 * 28
HIDDEN_SIZE = 256
NUM_CLASSES = 10

# --- Training ---
EPOCHS = 10
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 1000
LR = 0.05
SEED = 0
TORCH_THREADS = 1

# --- Distributed ---
BACKEND = "gloo"
MASTER_ADDR = "127.0.0.1"
MASTER_PORT = "29500"