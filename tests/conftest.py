"""Shared test fixtures and configuration"""

import pytest
import asyncio
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, AsyncMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


class InMemoryS3:
    """A fake boto3 S3 client backed by a dict, keyed ``bucket/key``.

    What KFP components upload, the adapter reads back. ``fail_uploads`` makes
    ``upload_file`` raise, like an unreachable S3.
    """

    class NoSuchKey(Exception):
        pass

    def __init__(self, fail_uploads: bool = False):
        self.objects: dict[str, bytes] = {}
        self.fail_uploads = fail_uploads
        self.upload_attempts: list[str] = []

    def upload_file(self, local_path, bucket, key):
        self.upload_attempts.append(f"{bucket}/{key}")
        if self.fail_uploads:
            raise ConnectionError("S3 is down")
        self.objects[f"{bucket}/{key}"] = Path(local_path).read_bytes()

    def put_object(self, Bucket, Key, Body):
        self.objects[f"{Bucket}/{Key}"] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, Bucket, Key):
        import io

        if f"{Bucket}/{Key}" not in self.objects:
            raise self.NoSuchKey(f"An error occurred (NoSuchKey) for {Key}")
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}

    def list_objects_v2(self, Bucket, Prefix, MaxKeys=1000):
        keys = sorted(k[len(Bucket) + 1 :] for k in self.objects if k.startswith(f"{Bucket}/{Prefix}"))[:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [{"Key": k} for k in keys]}

    def get_paginator(self, _method):
        return self

    def paginate(self, Bucket, Prefix):
        return [self.list_objects_v2(Bucket, Prefix)]

    def download_file(self, bucket, key, local_path):
        Path(local_path).write_bytes(self.objects[f"{bucket}/{key}"])

    def keys(self, prefix: str = "") -> set[str]:
        """Keys under ``prefix`` (in any bucket), relative to it."""
        return {
            k.split("/", 1)[1][len(prefix) :].lstrip("/") for k in self.objects if k.split("/", 1)[1].startswith(prefix)
        }


@pytest.fixture
def in_memory_s3():
    """The InMemoryS3 class, to build fakes with."""
    return InMemoryS3
