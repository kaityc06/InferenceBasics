# network
HOST = "127.0.0.1"
PORT = 8000

# model
MODEL = "cartesia-ai/hnet_1stage_L"  # Hugging Face repo; <repo name>.pt is downloaded from it unless CHECKPOINT is set
CHECKPOINT = None    # local path to a .pt checkpoint; None = download from MODEL
MODEL_CONFIG = None  # path to the official H-Net config JSON (1-stage only); None = hnet_1stage_L's architecture
DTYPE = "bfloat16"   # weights/activations dtype (Mamba's D and the residual projection always stay fp32)
DEVICE = None        # None = auto-pick cuda > mps > cpu; or set "cuda", "mps", "cpu"

# batching (continuous: requests join the running batch as soon as there's room and leave as soon as they finish)
MAX_BATCH_SIZE = 8           # most requests decoded together; more wait in a queue
PREFILL_BUDGET_BYTES = 2048  # most prompt bytes prefilled per iteration (one prompt is always admitted, however long); bounds how long new arrivals pause decoding

# generation (temperature and top-k apply to the whole batch); H-Net tokens are UTF-8 bytes
MAX_PROMPT_BYTES = 4096  # longer prompts keep only their last MAX_PROMPT_BYTES bytes
MAX_NEW_TOKENS = 128     # bytes generated for every request (clients can't change this)
TEMPERATURE = 1.0        # 0 = greedy
TOP_K = None             # None = sample from the full distribution
