"""Persistent Python 3.7 HTTP inference worker for MinkLoc3D inside Docker.

Runs inside ``ligands-minkowski_gpu-1`` (Python 3.7 + MinkowskiEngine, network_mode=host)
and serves batched raw logit predictions over a compact binary NumPy protocol on
``127.0.0.1:<port>``.

Launch inside container:
    python3 /app/scripts/xai_inference_worker.py --host 127.0.0.1 --port 18900
"""

import argparse
import gc
import json
import os
import struct
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import MinkowskiEngine as ME
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
SRC_DIR = ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import models  # noqa: E402
from evaluate_final_models import (  # noqa: E402
    find_checkpoint,
    infer_model_overrides,
    load_state_dict,
)

DATASET_SLUGS = {
    "TU": "thresholded-transform-uniform",
    "TP": "thresholded-transform-probabilistic",
    "UP": "unthresholded-transform-probabilistic",
}


class WorkerState(object):
    def __init__(self, device):
        self.device = device
        self.model = None
        self.dataset = None
        self.objective = None
        self.checkpoint_path = None
        self.num_classes = 91
        self.fallback_count = 0

    def load(self, dataset, objective="val_acc", checkpoint_path=None):
        if checkpoint_path:
            ckpt = Path(checkpoint_path)
        else:
            if dataset not in DATASET_SLUGS:
                raise ValueError("Unknown dataset: {}".format(dataset))
            sub = "accuracy-optimized" if objective == "val_acc" else "loss-optimized"
            ckpt = find_checkpoint(ROOT / sub, DATASET_SLUGS[dataset])

        # Skip reload if identical checkpoint is already resident on GPU
        if self.model is not None and self.checkpoint_path == str(ckpt):
            return

        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        os.chdir(str(SCRIPTS_DIR))
        state_dict = load_state_dict(ckpt)
        overrides = infer_model_overrides(state_dict)
        model = models.create("MinkLoc3D", overrides=overrides)
        model.load_state_dict(state_dict)
        model.to(self.device).eval()

        self.model = model
        self.dataset = dataset
        self.objective = objective
        self.checkpoint_path = str(ckpt)
        self.fallback_count = 0

    @torch.no_grad()
    def _forward_batch(self, coords_list, feats_list):
        coords_batch = ME.utils.batched_coordinates(coords_list)
        feats_batch = torch.cat(feats_list, dim=0)
        st = ME.SparseTensor(feats_batch, coords_batch, device=self.device)
        # Run heavy 3D sparse CNN backbone batched on GPU (100% batch-independent),
        # then pool NetVLAD grouped by exact feature-count so shorter masked clouds
        # are NEVER contaminated by zero-padding from larger masks in the same batch.
        if hasattr(self.model, "backbone") and hasattr(self.model, "pooling"):
            feat_st = self.model.backbone(st)
            if hasattr(self.model.pooling, "pooling") and hasattr(
                self.model.pooling.pooling, "net_vlad"
            ):
                nv = self.model.pooling.pooling.net_vlad
                decomposed = feat_st.decomposed_features
                bsz = len(decomposed)
                # Group identical-length feature tensors for fast exact GPU batching
                groups = {}
                for idx, f_t in enumerate(decomposed):
                    groups.setdefault(int(f_t.shape[0]), []).append((idx, f_t))
                out_t = None
                for length, items in groups.items():
                    stacked = torch.stack([it[1] for it in items], dim=0)
                    pooled = nv(stacked)
                    if getattr(self.model, "normalize_embeddings", False):
                        pooled = torch.nn.functional.normalize(pooled, dim=1)
                    if out_t is None:
                        out_t = torch.empty(
                            (bsz, pooled.shape[1]), device=pooled.device, dtype=torch.float32
                        )
                    idxs = [it[0] for it in items]
                    out_t[idxs] = pooled.float()
                if out_t is None:
                    return np.empty((0, self.num_classes), dtype=np.float32)
                return out_t.detach().cpu().numpy().astype(np.float32, copy=False)

        logits = self.model(st).float()
        return logits.detach().cpu().numpy().astype(np.float32, copy=False)

    @torch.no_grad()
    def predict_batch(self, offsets, coords_all, feats_all):
        if self.model is None:
            raise RuntimeError("No MinkLoc model loaded; call POST /load_model first.")

        bsz = len(offsets) - 1
        if bsz <= 0:
            return np.empty((0, self.num_classes), dtype=np.float32)

        coords_list = []
        feats_list = []
        for i in range(bsz):
            s = int(offsets[i])
            e = int(offsets[i + 1])
            if e <= s:
                # Deterministic non-empty dummy voxel for 0-point baseline masks
                c_t = torch.zeros((1, 3), dtype=torch.int32)
                f_t = torch.zeros((1, 1), dtype=torch.float32)
            else:
                c_t = torch.from_numpy(np.ascontiguousarray(coords_all[s:e], dtype=np.int32))
                f_t = torch.from_numpy(
                    np.ascontiguousarray(feats_all[s:e], dtype=np.float32).reshape(-1, 1)
                )
            coords_list.append(c_t)
            feats_list.append(f_t)

        try:
            out = self._forward_batch(coords_list, feats_list)
            if out.shape[0] == bsz:
                self.num_classes = int(out.shape[1])
                return out
        except RuntimeError:
            pass

        # Safe per-sample fallback if any ultra-sparse mask collapsed under strided convs
        rows = np.zeros((bsz, self.num_classes), dtype=np.float32)
        for i in range(bsz):
            try:
                single = self._forward_batch([coords_list[i]], [feats_list[i]])
                if single.shape[0] == 1:
                    rows[i] = single[0]
                    self.num_classes = int(single.shape[1])
            except RuntimeError:
                self.fallback_count += 1
        return rows


def make_handler(state):
    class XaiWorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            # Silence per-request stdout spam during batched inference
            return

        def _send_json(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, code, data, extra_headers=None):
            self.send_response(code)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(state.device),
                        "dataset": state.dataset,
                        "objective": state.objective,
                        "checkpoint": state.checkpoint_path,
                        "num_classes": state.num_classes,
                        "fallback_count": state.fallback_count,
                    },
                )
            else:
                self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""

            if self.path == "/load_model":
                try:
                    req = json.loads(body.decode("utf-8")) if body else {}
                    state.load(
                        dataset=req.get("dataset"),
                        objective=req.get("objective", "val_acc"),
                        checkpoint_path=req.get("checkpoint_path"),
                    )
                    self._send_json(
                        200,
                        {
                            "status": "loaded",
                            "dataset": state.dataset,
                            "objective": state.objective,
                            "checkpoint": state.checkpoint_path,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/predict_batch":
                try:
                    # Binary protocol:
                    #   uint32 B
                    #   int32 offsets[B + 1]
                    #   int32 coords[total_pts * 3]
                    #   float32 feats[total_pts]
                    if len(body) < 4:
                        raise ValueError("Empty binary payload")
                    bsz = struct.unpack_from("<I", body, 0)[0]
                    off_start = 4
                    off_end = off_start + (bsz + 1) * 4
                    offsets = np.frombuffer(body, dtype="<i4", count=bsz + 1, offset=off_start)
                    total_pts = int(offsets[-1])
                    coords_bytes = total_pts * 3 * 4
                    feats_bytes = total_pts * 4
                    expected_len = off_end + coords_bytes + feats_bytes
                    if len(body) != expected_len:
                        raise ValueError(
                            "Payload length mismatch: got {}, expected {}".format(
                                len(body), expected_len
                            )
                        )

                    coords = np.frombuffer(
                        body, dtype="<i4", count=total_pts * 3, offset=off_end
                    ).reshape(total_pts, 3)
                    feats = np.frombuffer(
                        body, dtype="<f4", count=total_pts, offset=off_end + coords_bytes
                    )

                    logits = state.predict_batch(offsets, coords, feats)
                    raw = np.ascontiguousarray(logits, dtype="<f4").tobytes()
                    self._send_bytes(
                        200,
                        raw,
                        extra_headers={
                            "X-Batch-Size": logits.shape[0],
                            "X-Num-Classes": logits.shape[1],
                            "X-Fallback-Count": state.fallback_count,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if self.path == "/shutdown":
                self._send_json(200, {"status": "shutting_down"})
                raise SystemExit(0)

            self._send_json(404, {"error": "Not found"})

    return XaiWorkerHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18900)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = WorkerState(device=device)
    server = HTTPServer((args.host, args.port), make_handler(state))
    print(
        "[xai_inference_worker] listening on http://{}:{} (device={})".format(
            args.host, args.port, device
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
