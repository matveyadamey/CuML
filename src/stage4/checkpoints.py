"""Atomic event journals referencing content-addressed, immutable model states."""
from __future__ import annotations

from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Mapping
import uuid

import numpy as np
import pandas as pd


def jsonable(value):
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if value is pd.NA or value is pd.NaT or value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _bytes(value):
    return json.dumps(jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _safe(value):
    result = re.sub(r"[^A-Za-z0-9_.-]", "_", str(value))
    if not result or result in (".", ".."):
        raise ValueError("invalid checkpoint event ID")
    return result


def _write(path, content):
    # fsync the writable handle: Windows does not guarantee fsync on rb handles.
    with Path(path).open("xb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


class CheckpointStore:
    """One event rename commits models, cursors, and prediction rows together."""

    format_version = 3

    def __init__(self, root, *, tree_store=None):
        self.root = Path(root).resolve()
        self.events = self.root / "events"
        self.models = self.root / "models"
        self.tree_store = Path(tree_store).resolve() if tree_store is not None else self.root / "native-trees"
        for path in (self.events, self.models, self.tree_store):
            path.mkdir(parents=True, exist_ok=True)
        self.latest = self.root / "LATEST"

    def _pointer(self, event_id):
        temporary = self.root / f".latest-{uuid.uuid4().hex}"
        _write(temporary, str(event_id).encode("utf-8"))
        os.replace(temporary, self.latest)

    def _model_path(self, relative):
        result = (self.root / relative).resolve()
        if not result.is_relative_to(self.models.resolve()):
            raise ValueError("checkpoint model reference escapes model store")
        return result

    def _verify_model(self, relative, expected=None, *, native=True):
        path = self._model_path(relative)
        model_file = path / "model.json"
        if not model_file.is_file() or (expected is not None and file_digest(model_file) != expected):
            raise ValueError("checkpoint model manifest integrity mismatch")
        state = json.loads(model_file.read_text(encoding="utf-8"))
        if native:
            for record in state.get("trees", []):
                tree = (path / record["path"]).resolve()
                if not tree.is_file() or file_digest(tree) != record["sha256"]:
                    raise ValueError("native tree checkpoint integrity mismatch")
        return path

    def persist_model(self, model):
        """Save only a small version manifest; accepted native trees are shared."""
        temporary = self.models / f".tmp-{uuid.uuid4().hex}"
        try:
            model.save(temporary, tree_store=self.tree_store)
            model_file = temporary / "model.json"
            if not model_file.is_file():
                raise ValueError("model.save did not produce model.json")
            key = file_digest(model_file)
            destination = self.models / key
            if destination.exists():
                self._verify_model(str(destination.relative_to(self.root)), key)
                shutil.rmtree(temporary)
            else:
                # temporary and destination have equal depth, preserving relative
                # shared-tree references inside model.json after publication.
                os.replace(temporary, destination)
            return str(destination.relative_to(self.root))
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def persist_proof(self, proof):
        """Store large immutable pretrain/anchor metadata once, by content hash."""
        content = _bytes(proof)
        key = hashlib.sha256(content).hexdigest()
        directory = self.root / "proofs"
        directory.mkdir(exist_ok=True)
        path = directory / f"{key}.json"
        if path.exists():
            if file_digest(path) != key:
                raise ValueError("pretrain proof integrity mismatch")
        else:
            temporary = directory / f".tmp-{uuid.uuid4().hex}"
            _write(temporary, content)
            os.replace(temporary, path)
        return {"path": str(path), "sha256": key}

    def load_proof(self, reference):
        path = Path(reference["path"])
        if not path.is_file() or file_digest(path) != reference["sha256"]:
            raise ValueError("pretrain proof integrity mismatch")
        return json.loads(path.read_text(encoding="utf-8"))

    def load_event(self, event_id):
        path = self.events / _safe(event_id)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"incomplete checkpoint event: {event_id}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != self.format_version or manifest.get("event_id") != str(event_id):
            raise ValueError("checkpoint format/event mismatch")
        for relative, expected in manifest["files"].items():
            file = (path / relative).resolve()
            if not file.is_relative_to(path.resolve()) or not file.is_file() or file_digest(file) != expected:
                raise ValueError(f"checkpoint file integrity mismatch: {relative}")
        state = json.loads((path / "state.json").read_text(encoding="utf-8"))
        if digest(state) != manifest["state_sha256"]:
            raise ValueError("checkpoint state integrity mismatch")
        for relative, expected in manifest.get("model_manifests", {}).items():
            self._verify_model(relative, expected, native=False)
        return {"event_id": str(event_id), "state": state, "path": path, "manifest": manifest}

    def commit(self, event_id, state, *, models=None, changed_models=None, predictions=None, updates=None, prediction_files=None):
        payload = jsonable(dict(state))
        payload.setdefault("event_id", str(event_id))
        refs = dict(payload.get("model_refs", {}))
        if models:
            changed = set(models) if changed_models is None else set(changed_models)
            for name in sorted(changed):
                refs[name] = self.persist_model(models[name])
        payload["model_refs"] = refs
        prediction_rows = predictions if predictions is not None else payload.get("raw_predictions", [])
        update_rows = updates or []
        prediction_hasher = hashlib.sha256()
        for row in prediction_rows:
            prediction_hasher.update(_bytes(row) + b"\n")
        file_records = [(str(path), file_digest(path)) for path in (prediction_files or [])]
        for _, checksum in file_records:
            prediction_hasher.update(checksum.encode("ascii"))
        payload["predictions_sha256"] = prediction_hasher.hexdigest()
        payload["updates_sha256"] = digest(update_rows)
        destination = self.events / _safe(event_id)
        if destination.exists():
            existing = self.load_event(event_id)
            if digest(payload) != existing["manifest"]["state_sha256"]:
                raise ValueError("checkpoint event already committed with different state")
            for relative, expected in existing["manifest"].get("model_manifests", {}).items():
                self._verify_model(relative, expected)
            return destination
        temporary = self.events / f".tmp-{uuid.uuid4().hex}"
        temporary.mkdir()
        try:
            _write(temporary / "state.json", _bytes(payload))
            if prediction_rows:
                with (temporary / "predictions.jsonl").open("xb") as stream:
                    for row in prediction_rows:
                        stream.write(_bytes(row) + b"\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            if file_records:
                chunks = temporary / "predictions"
                chunks.mkdir()
                for index, (source, expected) in enumerate(file_records):
                    target = chunks / f"{index:06d}.parquet"
                    shutil.copyfile(source, target)
                    with target.open("r+b") as stream:
                        stream.flush()
                        os.fsync(stream.fileno())
                    if file_digest(target) != expected:
                        raise ValueError("trial OOF chunk changed during publication")
            if update_rows:
                _write(temporary / "updates.jsonl", b"".join(_bytes(row) + b"\n" for row in update_rows))
            files = {str(path.relative_to(temporary)): file_digest(path) for path in temporary.rglob("*") if path.is_file()}
            manifests = {relative: file_digest(self._verify_model(relative, native=False) / "model.json")
                         for relative in set(refs.values())}
            manifest = {"format_version": self.format_version, "event_id": str(event_id),
                        "state_sha256": digest(payload), "files": files, "model_manifests": manifests}
            _write(temporary / "manifest.json", _bytes(manifest))
            # This rename, not LATEST, is the transaction's commit point.
            os.replace(temporary, destination)
            self._pointer(event_id)
            return destination
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def load_latest(self):
        candidates = []
        for path in self.events.iterdir():
            if not path.is_dir() or path.name.startswith(".tmp-"):
                continue
            state_file = path / "state.json"
            if not state_file.is_file():
                raise ValueError("incomplete published checkpoint event")
            state = json.loads(state_file.read_text(encoding="utf-8"))
            candidates.append((state.get("covered_until", state.get("event_time", state["event_id"])), state["event_id"]))
        if not candidates:
            return None
        _, event_id = max(candidates)
        snapshot = self.load_event(event_id)
        # Repair a power-cut gap after the event rename but before LATEST.
        if not self.latest.is_file() or self.latest.read_text(encoding="utf-8") != event_id:
            self._pointer(event_id)
        return snapshot

    def read_predictions(self):
        frames = []
        for path in sorted(self.events.iterdir()):
            if not path.is_dir() or path.name.startswith(".tmp-"):
                continue
            state = json.loads((path / "state.json").read_text(encoding="utf-8"))
            self.load_event(state["event_id"])
            source = path / "predictions.jsonl"
            if source.is_file():
                with source.open(encoding="utf-8") as stream:
                    frames.append(pd.DataFrame(json.loads(line) for line in stream))
            for chunk in sorted((path / "predictions").glob("*.parquet")):
                frames.append(pd.read_parquet(chunk))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def read_prediction_rows(self):
        rows = []
        for path in sorted(self.events.iterdir()):
            if not path.is_dir() or path.name.startswith(".tmp-"):
                continue
            state = json.loads((path / "state.json").read_text(encoding="utf-8"))
            self.load_event(state["event_id"])
            predictions = path / "predictions.jsonl"
            if predictions.is_file():
                with predictions.open(encoding="utf-8") as stream:
                    rows.extend(json.loads(line) for line in stream)
            for chunk in sorted((path / "predictions").glob("*.parquet")):
                rows.extend(pd.read_parquet(chunk).to_dict("records"))
        return rows

    def load_models(self, snapshot, loader):
        expected = snapshot["manifest"].get("model_manifests", {})
        return {name: loader(self._verify_model(relative, expected.get(relative)))
                for name, relative in snapshot["state"].get("model_refs", {}).items()}
