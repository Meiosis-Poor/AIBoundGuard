"""Execute exactly one dataset job in a fresh process."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from ai_patch_dataset.agent import generate_sample


def main() -> int:
    os.chdir(ROOT)
    if len(sys.argv) != 2:
        raise SystemExit("run_one.py requires one frozen job file")
    job_path = Path(sys.argv[1]).resolve()
    jobs_root = (Path(config.DATASET_OUTPUT_ROOT).parent / "jobs").resolve()
    if jobs_root not in job_path.parents:
        raise ValueError("job file must be inside the current run's jobs directory")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result = generate_sample(
        job["model"],
        job["requirement"],
        ROOT / job["project_path"],
        job["project"],
        job["task_slug"],
        job.get("project_metadata"),
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
