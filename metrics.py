import time
from typing import Any, Dict, List

import numpy as np

# ---------- 1) Object Throughput (MB/s) ----------


def measure_object_throughput(
    minio_client, total_gb: int, object_mb: int, prefix: str
) -> Dict[str, float]:
    total_bytes = total_gb * (1024**3)
    object_bytes = object_mb * (1024**2)

    # clean previous
    minio_client.remove_prefix(prefix)

    # upload
    up_bytes, up_time = minio_client.upload_synthetic(prefix, total_bytes, object_bytes)
    upload_MBps = (up_bytes / (1024**2)) / max(up_time, 1e-6)

    # download
    dl_bytes, dl_time = minio_client.download_prefix(prefix, dest_dir=".dl_tmp")
    download_MBps = (dl_bytes / (1024**2)) / max(dl_time, 1e-6)

    # cleanup
    try:
        import shutil

        shutil.rmtree(".dl_tmp", ignore_errors=True)
        minio_client.remove_prefix(prefix)
    except Exception:
        pass

    return {"upload_MBps": upload_MBps, "download_MBps": download_MBps}


# ---------- 2) Vector Search Latency (ms) ----------


def measure_query_latency(index, query_vectors: np.ndarray, k: int) -> Dict[str, float]:
    times = []
    for i in range(len(query_vectors)):
        q = query_vectors[i : i + 1]
        t0 = time.time()
        _ = index.search(q, k)
        times.append((time.time() - t0) * 1000.0)
    return {
        "avg_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "n": len(times),
    }


# ---------- 3) Query Consistency (%) ----------


def measure_query_consistency(
    index, base_vectors: np.ndarray, trials: int = 100, k: int = 1
) -> float:
    """
    Update a random vector -> immediate query -> check if top-1 is the updated id.
    We rebuild index on update in VectorIndex to ensure determinism.
    """
    n = len(base_vectors)
    fresh = 0
    for _ in range(trials):
        idx = np.random.randint(0, n)
        new_vec = np.random.randn(1, base_vectors.shape[1]).astype("float32")
        index.update(idx, new_vec)
        D, I = index.search(new_vec, k=k)
        if idx in I[0]:
            fresh += 1
    return (fresh / trials) * 100.0


# ---------- 4) Index Build Time (sec) ----------


def measure_index_build_time(
    index_ctor, embeddings: np.ndarray, metadata: list[dict] | None
) -> float:
    idx = index_ctor()
    t0 = time.time()
    idx.build(embeddings, metadata=metadata)
    return time.time() - t0


# ---------- 5) Storage Cost per TB/month (USD) ----------


def estimate_storage_cost_per_tb_month(
    disk_cost_usd_per_tb_month: float, server_cost_usd_per_month: float
) -> float:
    # Simplified: disk cost + amortized server share per TB
    return float(disk_cost_usd_per_tb_month + (server_cost_usd_per_month / 10.0))


# ---------- 6) Query Cost per 1K queries (USD) ----------


def estimate_query_cost_per_1k(
    latency_stats_ms: Dict[str, float], cpu_watts: float, kwh_cost_usd: float
) -> float:
    # Energy ~ power * time. For 1000 queries at avg latency:
    total_ms = latency_stats_ms["avg_ms"] * 1000.0
    watt_seconds = cpu_watts * (total_ms / 1000.0)
    kwh = watt_seconds / (1000.0 * 3600.0)
    return float(kwh * kwh_cost_usd)


# ---------- 7) Scalability ----------


def measure_scalability(
    index_ctor, embeddings: np.ndarray, sizes: List[int], k: int
) -> Dict[int, Dict[str, float]]:
    results = {}
    for sz in sizes:
        sub = embeddings[: min(sz, len(embeddings))]
        md = [{} for _ in range(len(sub))]
        idx = index_ctor()
        idx.build(sub, metadata=md)
        q = sub[: min(500, len(sub))]  # sample queries
        stats = measure_query_latency(idx, q, k)
        results[sz] = stats
    return results


# ---------- 8) Metadata Filtering Speed (ms) ----------


def measure_metadata_filter(index, embeddings: np.ndarray) -> Dict[str, float]:
    """
    Attach fake metadata topic labels evenly, then compare filtered vs unfiltered.
    """
    n = len(embeddings)
    topics = ["finance", "sports", "tech", "world"]
    meta = [{"topic": topics[i % len(topics)]} for i in range(n)]
    # rebuild to attach metadata
    index.build(embeddings, metadata=meta)

    # choose a query and topic
    q = embeddings[0:1]
    topic = meta[0]["topic"]

    # unfiltered
    t0 = time.time()
    _ = index.search(q, k=10)
    unfiltered_ms = (time.time() - t0) * 1000.0

    # filtered
    t0 = time.time()
    _ = index.search_with_filter(q, k=10, metadata_filter={"topic": topic})
    filtered_ms = (time.time() - t0) * 1000.0

    return {"unfiltered_ms": float(unfiltered_ms), "filtered_ms": float(filtered_ms)}


# ---------- 9) Tenant Isolation ----------


def _tenant_query_worker(
    shared_embeddings: np.ndarray,
    ctor,
    k: int,
    qps: int,
    duration_sec: int,
    out_dict,
    key,
):
    idx = ctor()
    md = [{} for _ in range(len(shared_embeddings))]
    idx.build(shared_embeddings, metadata=md)
    times = []
    end = time.time() + duration_sec
    while time.time() < end:
        t1 = time.time()
        q_idx = np.random.randint(0, len(shared_embeddings))
        _ = idx.search(shared_embeddings[q_idx : q_idx + 1], k)
        times.append((time.time() - t1) * 1000.0)
        # throttle to approximate QPS
        target_sleep = max(0.0, (1.0 / max(qps, 1)) - (time.time() - t1))
        if target_sleep > 0:
            time.sleep(target_sleep)
    out_dict[key] = {
        "avg_ms": float(np.mean(times)) if times else 0.0,
        "p95_ms": float(np.percentile(times, 95)) if times else 0.0,
        "count": len(times),
    }


def measure_tenant_isolation(
    index_ctor,
    embeddings: np.ndarray,
    tenants: int,
    qps: int,
    duration_sec: int,
    k: int,
) -> Dict[str, Any]:
    # Use multiprocessing manager dict
    import multiprocessing as mp

    manager = mp.Manager()
    out = manager.dict()
    procs = []
    for t in range(tenants):
        p = mp.Process(
            target=_tenant_query_worker,
            args=(embeddings, index_ctor, k, qps, duration_sec, out, f"tenant_{t + 1}"),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
    return dict(out)


# ---------- 10) Auto-scaling Behavior (spike curve) ----------


def measure_spike_curve(
    index, embeddings: np.ndarray, qps_levels: List[int], k: int
) -> Dict[int, float]:
    """
    Not true auto-scaling for MinIO/FAISS; this just shows latency under spikes.
    """
    results = {}
    for qps in qps_levels:
        # run for fixed window ~2 seconds to get average latency per query
        window = 2.0
        end = time.time() + window
        latencies = []
        while time.time() < end:
            t0 = time.time()
            q_idx = np.random.randint(0, len(embeddings))
            _ = index.search(embeddings[q_idx : q_idx + 1], k)
            latencies.append((time.time() - t0) * 1000.0)
            # throttle towards target qps
            sleep = max(0.0, (1.0 / qps) - (time.time() - t0))
            if sleep > 0:
                time.sleep(sleep)
        results[qps] = float(np.mean(latencies)) if latencies else 0.0
    return results
