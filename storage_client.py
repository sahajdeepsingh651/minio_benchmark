import io
import os
import time

from minio import Minio
from minio.error import S3Error


class MinIOClient:
    def __init__(
        self, endpoint, access_key, secret_key, secure=False, bucket="vector-bench"
    ):
        self.client = Minio(
            endpoint, access_key=access_key, secret_key=secret_key, secure=secure
        )
        self.bucket = bucket
        if not self.client.bucket_exists(bucket):
            self.client.make_bucket(bucket)

    # Basic file ops
    def upload_file(self, object_name: str, filepath: str):
        size = os.path.getsize(filepath)
        self.client.fput_object(self.bucket, object_name, filepath)
        return size

    def download_file(self, object_name: str, dest_path: str):
        self.client.fget_object(self.bucket, object_name, dest_path)
        return os.path.getsize(dest_path) if os.path.exists(dest_path) else 0

    def put_bytes(self, object_name: str, b: bytes):
        bio = io.BytesIO(b)
        bio.seek(0)
        self.client.put_object(self.bucket, object_name, bio, length=len(b))
        return len(b)

    def stat(self, object_name: str):
        return self.client.stat_object(self.bucket, object_name)

    def remove_prefix(self, prefix: str):
        # Danger: bulk delete
        objects = self.client.list_objects(self.bucket, prefix=prefix, recursive=True)
        for obj in objects:
            try:
                self.client.remove_object(self.bucket, obj.object_name)
            except S3Error:
                pass

    # Throughput helpers
    def upload_synthetic(
        self, prefix: str, total_size_bytes: int, object_size_bytes: int
    ):
        import secrets

        n_objects = max(1, total_size_bytes // object_size_bytes)
        leftover = total_size_bytes - n_objects * object_size_bytes
        sizes = [object_size_bytes] * n_objects
        if leftover > 0:
            sizes.append(leftover)

        start = time.time()
        total = 0
        for i, sz in enumerate(sizes):
            # generate random bytes in chunks to avoid big memory
            chunk = 4 * 1024 * 1024
            bytes_left = sz
            object_name = f"{prefix}obj_{i:07d}.bin"
            pipe = io.BytesIO()
            while bytes_left > 0:
                n = min(chunk, bytes_left)
                pipe.write(secrets.token_bytes(n))
                bytes_left -= n
            pipe.seek(0)
            self.client.put_object(self.bucket, object_name, pipe, length=sz)
            total += sz
        elapsed = time.time() - start
        return total, elapsed

    def download_prefix(self, prefix: str, dest_dir: str):
        os.makedirs(dest_dir, exist_ok=True)
        total = 0
        start = time.time()
        for obj in self.client.list_objects(self.bucket, prefix=prefix, recursive=True):
            dest_path = os.path.join(dest_dir, os.path.basename(obj.object_name))
            self.client.fget_object(self.bucket, obj.object_name, dest_path)
            total += os.path.getsize(dest_path)
        elapsed = time.time() - start
        return total, elapsed
