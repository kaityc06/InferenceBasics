# network
HOST = "127.0.0.1"
PORT = 8000

# model
MODEL = "cartesia-ai/hnet_1stage_L"  # Hugging Face repo; <repo name>.pt is downloaded from it unless CHECKPOINT is set
CHECKPOINT = None    # local path to a .pt checkpoint; None = download from MODEL
MODEL_CONFIG = None  # path to the official H-Net config JSON (1-stage only); None = hnet_1stage_L's architecture
DTYPE = "bfloat16"   # weights/activations dtype (Mamba's D and the residual projection always stay fp32)
DEVICE = None        # None = auto-pick cuda > mps > cpu; or set "cuda", "mps", "cpu"

# batching
MAX_BATCH_SIZE = 8           # max requests that have been started and not yet finished, limits amount of memory currently being occupied
PREFILL_CHUNK_BYTES = 512    # max prompt bytes prefilled per iteration, summed over every request packed into that iteration (chunked prefill: longer prompts are split across iterations); bounds how long new arrivals pause decoding and the packed prefill's peak memory (it grows with this total). With one request the slice is padded up to the Mamba SSD chunk size (256), so keep it a multiple of that

# generation
MAX_PROMPT_BYTES = 4096  # longer prompts keep only their last MAX_PROMPT_BYTES bytes
MAX_NEW_TOKENS = 128     # bytes generated for every request (clients can't change this)
TEMPERATURE = 1.0        # 0 = greedy
TOP_K = None             # None = sample from the full distribution
