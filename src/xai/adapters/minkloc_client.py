"""Host-side HTTP client for the Dockerized MinkLoc3D inference worker."""

from __future__ import annotations

import http.client
import json
import struct
import subprocess
import time
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

import numpy as np

from src.xai.adapters.base import ModelAdapter


class MinkLocAdapter(ModelAdapter):
    """Batched inference adapter communicating with ``xai_inference_worker.py`` in Docker."""

    def __init__(
        self,
        checkpoint_path: Path,
        dataset_name: str,
        objective: str = "val_acc",
        worker_url: str = "http://127.0.0.1:18900",
        container_name: str = "ligands-minkowski_gpu-1",
        auto_start_docker: bool = True,
        timeout_sec: float = 120.0,
    ) -> None:
        self.model_name = "minkloc"
        self.dataset_name = dataset_name
        self.objective = objective
        self.checkpoint_path = Path(checkpoint_path)
        self.worker_url = worker_url.rstrip("/")
        parsed = urlparse(self.worker_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 18900
        self.container_name = container_name
        self.timeout_sec = timeout_sec
        self._conn: http.client.HTTPConnection | None = None

        if not self.is_healthy():
            if not auto_start_docker:
                raise ConnectionError(
                    f"MinkLoc worker is not reachable at {self.worker_url}. "
                    f"Start it inside {self.container_name} or pass --auto-start-docker."
                )
            self._start_docker_worker()

        self._load_model()

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def is_healthy(self) -> bool:
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            return resp.status == 200
        except OSError:
            return False

    def _start_docker_worker(self) -> None:
        subprocess.run(
            ["docker", "start", self.container_name],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        # Launch the persistent worker inside the running container (detached)
        subprocess.run(
            [
                "docker",
                "exec",
                "-d",
                self.container_name,
                "python3",
                "/app/scripts/xai_inference_worker.py",
                "--host",
                self.host,
                "--port",
                str(self.port),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.time() + 30.0
        while time.time() < deadline:
            if self.is_healthy():
                return
            time.sleep(0.5)
        raise TimeoutError(
            f"Timed out waiting for MinkLoc worker on {self.worker_url} inside {self.container_name}"
        )

    def _load_model(self) -> None:
        payload = json.dumps(
            {
                "dataset": self.dataset_name,
                "objective": self.objective,
            }
        ).encode("utf-8")
        conn = self._get_conn()
        conn.request(
            "POST",
            "/load_model",
            body=payload,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            self._reset_conn()
            raise RuntimeError(f"MinkLoc /load_model failed ({resp.status}): {body}")

    def _post_binary_chunk(
        self, chunk: Sequence[tuple[np.ndarray, np.ndarray]]
    ) -> np.ndarray:
        bsz = len(chunk)
        offsets = np.zeros(bsz + 1, dtype="<i4")
        coords_parts: list[np.ndarray] = []
        feats_parts: list[np.ndarray] = []
        total = 0
        for i, (idx_zyx, vals) in enumerate(chunk):
            n_i = int(len(idx_zyx))
            total += n_i
            offsets[i + 1] = total
            if n_i > 0:
                coords_parts.append(np.ascontiguousarray(np.rint(idx_zyx), dtype="<i4"))
                feats_parts.append(np.ascontiguousarray(vals, dtype="<f4").reshape(-1))

        if coords_parts:
            coords_cat = np.concatenate(coords_parts, axis=0)
            feats_cat = np.concatenate(feats_parts, axis=0)
        else:
            coords_cat = np.empty((0, 3), dtype="<i4")
            feats_cat = np.empty(0, dtype="<f4")

        payload = (
            struct.pack("<I", bsz)
            + offsets.tobytes()
            + coords_cat.tobytes()
            + feats_cat.tobytes()
        )

        last_err: Exception | None = None
        for attempt in range(2):
            try:
                conn = self._get_conn()
                conn.request(
                    "POST",
                    "/predict_batch",
                    body=payload,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(len(payload)),
                    },
                )
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(
                        f"MinkLoc /predict_batch failed ({resp.status}): {raw.decode('utf-8', errors='replace')}"
                    )
                out_b = int(resp.getheader("X-Batch-Size", str(bsz)))
                out_c = int(resp.getheader("X-Num-Classes", "91"))
                return np.frombuffer(raw, dtype="<f4").reshape(out_b, out_c).copy()
            except (OSError, http.client.HTTPException) as exc:
                last_err = exc
                self._reset_conn()
        raise RuntimeError(f"MinkLoc worker request failed after retry: {last_err}")

    def predict_logits_batch(
        self,
        clouds: Sequence[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 128,
    ) -> np.ndarray:
        n_total = len(clouds)
        if n_total == 0:
            return np.empty((0, 91), dtype=np.float32)

        outputs: list[np.ndarray] = []
        for start in range(0, n_total, batch_size):
            chunk = clouds[start : start + batch_size]
            outputs.append(self._post_binary_chunk(chunk))
        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        self._reset_conn()
