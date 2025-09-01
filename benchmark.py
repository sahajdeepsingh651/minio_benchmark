import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    DATA_LIMIT,
    DATASET_PATH,
    EMBED_DIM,
    EMBED_MODEL,
    MINIO_ACCESS_KEY,
    MINIO_BUCKET,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
    TEXT_COLUMN,
    TOP_K,
    USE_COSINE,
    USE_RANDOM_EMBEDDINGS,
    THROUGHPUT_TOTAL_SIZE_GB,
    THROUGHPUT_OBJECT_SIZE_MB,
    THROUGHPUT_PREFIX,
)
from dataset_loader import load_texts
from index_wrapper.vector_index import VectorIndex
from metrics import (
    measure_index_build_time,
    measure_metadata_filter,
    measure_object_throughput,
    measure_query_consistency,
    measure_query_latency,
    measure_scalability,
    measure_spike_curve,
    measure_tenant_isolation,
)
from storage_client import MinIOClient


def main():
    # -----------------------
    # Step 1: Load documents
    # -----------------------
    docs = load_texts(DATASET_PATH, text_column=TEXT_COLUMN, limit=DATA_LIMIT)
    print(f"Loaded {len(docs)} documents")

    # -----------------------
    # Step 2: Generate embeddings
    # -----------------------
    if USE_RANDOM_EMBEDDINGS:
        print("Using random embeddings...")
        embeddings = np.random.randn(len(docs), EMBED_DIM).astype("float32")
    else:
        print(f"Loading model {EMBED_MODEL}...")
        model = SentenceTransformer(EMBED_MODEL)
        embeddings = model.encode(docs, batch_size=64, show_progress_bar=True).astype(
            "float32"
        )
    print(f"Embeddings shape: {embeddings.shape}")

    # # -----------------------
    # # Step 3: Build index
    # # -----------------------
    # index = FaissHNSWWrap(dim=EMBED_DIM, use_cosine=USE_COSINE)
    # build_time, mem_used = measure_index_build_time(
    #     lambda: FaissHNSWWrap(dim=EMBED_DIM, use_cosine=USE_COSINE), embeddings
    # )
    # print(f"Index built in {build_time:.2f}s using {mem_used / 1e6:.1f} MB")
    #
    # # -----------------------
    # Step 3: Build index (using VectorIndex)
    # -----------------------
    index = VectorIndex(dim=EMBED_DIM, use_cosine=USE_COSINE)
    build_time = measure_index_build_time(
        lambda: VectorIndex(dim=EMBED_DIM, use_cosine=USE_COSINE),
        embeddings,
        metadata=None,
    )
    print(f"Index built in {build_time:.2f}s")

    # Step 4: Init MinIO client
    # -----------------------
    minio_client = MinIOClient(
        endpoint=MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
        bucket=MINIO_BUCKET,
    )

    # -----------------------
    # Step 5: Run Benchmarks
    # -----------------------
    print("\n--- Running Benchmarks ---")

    # Object throughput
    tp = measure_object_throughput(
        minio_client,
        THROUGHPUT_TOTAL_SIZE_GB,
        THROUGHPUT_OBJECT_SIZE_MB,
        THROUGHPUT_PREFIX,
    )
    up_rate = tp["upload_MBps"]
    down_rate = tp["download_MBps"]
    print(
        f"Throughput - Upload: {up_rate / 1e6:.2f} MB/s | "
        f"Download: {down_rate / 1e6:.2f} MB/s"
    )

    # Query latency
    latency = measure_query_latency(index, embeddings, k=TOP_K)
    print(f"Query latency p95: {latency['p95_ms']:.2f} ms")

    # Consistency
    consistency = measure_query_consistency(index, embeddings, trials=50, k=TOP_K)
    print(f"Consistency success: {consistency['success_rate']:.2f}")

    # Scalability

    scal_results = measure_scalability(
        lambda: VectorIndex(dim=EMBED_DIM, use_cosine=USE_COSINE),
        embeddings,
        [1000, 5000, 10000],
    )
    # Metadata filter
    filter_results = measure_metadata_filter(index, embeddings)
    print("Metadata filter:", filter_results)

    # -----------------------
    # Tenant isolation
    # -----------------------
    tenant_results = measure_tenant_isolation(
        lambda: VectorIndex(dim=EMBED_DIM, use_cosine=USE_COSINE),
        embeddings,
        tenants=2,
        qps=10,
        duration_sec=5,
        k=TOP_K,
    )
    print("Tenant isolation:", tenant_results)

    # -----------------------
    # Spike curve
    # -----------------------
    spike_results = measure_spike_curve(
        index, embeddings, qps_levels=[50, 100, 200], k=TOP_K
    )
    print("Spike curve:", spike_results)


if __name__ == "__main__":
    main()
