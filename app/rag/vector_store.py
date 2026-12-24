"""Small-corpus exact search with a transactionally replaced SQLite snapshot."""
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import uuid

import numpy as np

from .schemas import Passage

FORMAT = 1


@dataclass
class Index:
    version: str
    config: dict
    passages: list[Passage]
    vectors: np.ndarray


def checksum(version, config, rows):
    h = hashlib.sha256(json.dumps([FORMAT, version, config], sort_keys=True).encode())
    for key, payload, vector in rows:
        for field in (key.encode(), payload.encode(), vector):
            h.update(len(field).to_bytes(8, "big"))
            h.update(field)
    return h.hexdigest()


def validate(vectors, dim, count):
    if (not count or vectors.shape != (count, dim) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
        raise ValueError("Invalid index vectors")


def read_index(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Corrupt document index")
        fmt, version, cfg, expected = db.execute("SELECT * FROM snapshot").fetchone()
        config = json.loads(cfg)
        rows = db.execute("SELECT id, payload, vector FROM passages ORDER BY id").fetchall()
    if fmt != FORMAT or checksum(version, config, rows) != expected:
        raise ValueError("Document index integrity failure")
    passages = [Passage.model_validate_json(row[1]) for row in rows]
    if [p.passage_id for p in passages] != [r[0] for r in rows]:
        raise ValueError("Index metadata mismatch")
    vectors = np.vstack([np.frombuffer(row[2], dtype="<f4") for row in rows])
    validate(vectors, config["dimension"], len(passages))
    return Index(version, config, passages, vectors)


def save_index(path, config, passages, vectors, previous_version=None):
    validate(vectors, config["dimension"], len(passages))
    version = uuid.uuid4().hex
    rows = sorted((p.passage_id, p.model_dump_json(), np.asarray(v, dtype="<f4").tobytes())
                  for p, v in zip(passages, vectors))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS snapshot(fmt INTEGER, version TEXT, config TEXT, checksum TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS passages(id TEXT PRIMARY KEY, payload TEXT, vector BLOB)")
        if db.execute("SELECT version FROM snapshot").fetchone() != (
                (previous_version,) if previous_version else None):
            raise ValueError("Concurrent index modification")
        db.execute("DELETE FROM snapshot")
        db.execute("DELETE FROM passages")
        db.executemany("INSERT INTO passages VALUES (?,?,?)", rows)
        db.execute("INSERT INTO snapshot VALUES (?,?,?,?)",
                   (FORMAT, version, json.dumps(config), checksum(version, config, rows)))
    return version
