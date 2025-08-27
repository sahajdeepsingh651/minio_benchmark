# MinIO connection
MINIO_ENDPOINT = "localhost:9000"
MINIO_ACCESS_KEY = "minioadmin"
MINIO_SECRET_KEY = "minioadmin"
MINIO_SECURE = False
MINIO_BUCKET = "vector-bench"
# Dataset
# ag_news is the train dataset of https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset?resource=download
DATASET_PATH = "data/ag_news.csv"


# set your text column for CSV which column to use for Embeddings
TEXT_COLUMN = "Description"
DATA_LIMIT = (
    100_000  # None or an int to cap docs ,we are capping the number of rows here
)

# Embeddings
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384  # all-MiniLM-L6-v2 = 384
# True to bypass model for quick dry runs ,for checking throughtput of uploading ,we dont need real Embeddings vector from the model ,we have generated random vectors of fixed Embeddings dimension(EMBED_DIM)
USE_RANDOM_EMBEDDINGS = False

# Index
USE_COSINE = True  # if True, do cosine; else L2
TOP_K = 10  # how many results to return

# Throughput test (synthetic object io)
THROUGHPUT_TOTAL_SIZE_GB = 2  # change up to 1024 for 1TB
THROUGHPUT_OBJECT_SIZE_MB = 64  # size per object
THROUGHPUT_PREFIX = "throughput-test/"

# Query latency
LATENCY_NUM_QUERIES = 1000  # number of query vectors

# Consistency test
CONSISTENCY_TRIALS = 100

# Scalability steps (subset sizes)
SCALABILITY_SIZES = [10_000, 50_000, 100_000]  # adjust per RAM

# Tenant isolation
TENANTS = 3
TENANT_QPS = 50
TENANT_DURATION_SEC = 10

# Autoscaling-ish (spike loads on index)
SPIKE_QPS_LEVELS = [100, 500, 1000, 2000]

# Cost modeling (very rough)
DISK_COST_USD_PER_TB_MONTH = 18.0  # e.g., on-prem amortized
POWER_WATTS_CLUSTER = 150.0
KWH_COST_USD = 0.12
SERVER_COST_USD_PER_MONTH = 120.0  # amortized share
QUERY_CPU_WATTS = 25.0  # approximate CPU draw during queries
