from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from tts_arena.schemas import EvaluationRecord


class RunStore:
    def __init__(self, root: Path):
        self.root = root
        self.runs_dir = root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def create_run(self, metadata: dict) -> tuple[str, Path]:
        run_id = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:6]}"
        run_dir = self.runs_dir / run_id
        (run_dir / "audio").mkdir(parents=True)
        (run_dir / "metadata.json").write_text(json.dumps({"run_id": run_id, **metadata}, indent=2))
        return run_id, run_dir

    def write_records(self, run_dir: Path, records: list[EvaluationRecord]) -> None:
        (run_dir / "results.json").write_text(json.dumps([record.to_dict() for record in records], indent=2))

    def list_run_ids(self) -> list[str]:
        return sorted((path.name for path in self.runs_dir.iterdir() if path.is_dir()), reverse=True)

    def load_records(self, run_id: str) -> list[EvaluationRecord]:
        source = self.runs_dir / run_id / "results.json"
        if not source.exists():
            return []
        return [EvaluationRecord.from_dict(item) for item in json.loads(source.read_text())]
