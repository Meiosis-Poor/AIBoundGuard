from pathlib import Path


ROOT = Path(__file__).resolve().parent
API_KEY_FILE = ROOT.parent / "api-key.py"

BOUNDARY_MODEL = "gpt-5.4"
BOUNDARY_SAMPLE = (
    "ai_patch_dataset/runs/opencode_agent_main_20260813_231914/samples/"
    "boltons/atomic-directory-sync-explicit-v2/gpt-5.4"
)
BOUNDARY_ANALYSIS_DIR = "boundary_analysis"
BOUNDARY_REUSE_PLAN = True
BOUNDARY_VERIFY_FULL_REBUILD = True

# One-off dataset job defaults. Batch jobs replace these values through their
# frozen job record, while API credentials always come from api-key.py.
DATASET_MODEL = "gpt-5.4"
DATASET_REQUIREMENT = (
    "Add a keyword-only drop_query_keys=None option to w3lib.url.canonicalize_url. "
    "It accepts an iterable of decoded, case-sensitive query parameter names and removes "
    "every occurrence before the remaining pairs are sorted and encoded. None and an empty "
    "iterable preserve current behavior, and duplicate values for retained keys remain intact. "
    "Include tests for encoded names, duplicates, empty input, and one-shot iterables."
)
DATASET_PROJECT = ROOT / "ai_patch_dataset" / "projects" / "w3lib"

OPENCODE_EXE = ROOT.parent / ".venv" / "Scripts" / "opencode.exe"
OPENCODE_VERSION = "1.18.18"
DATASET_AGENT_TEST_DIR = "_agent_tests"
DATASET_RUN_NAME = "opencode_agent_final_20260814_003234"
DATASET_OUTPUT_ROOT = ROOT / "ai_patch_dataset" / "runs" / DATASET_RUN_NAME / "samples"
DATASET_TASK_SOURCE = ROOT / "ai_patch_dataset" / "samples"

# Only models that completed the OpenCode capability probe are admitted to the
# formal matrix. API credentials and exact endpoint names still come from api-key.py.
DATASET_MODELS = ("gpt-5.4", "Kimi-K2.7-Code", "glm-5.2", "qwen3.6-plus")
DATASET_RETRY_FAILED = True
DATASET_BATCH_LIMIT = 1
DATASET_MAX_SAMPLE_ATTEMPTS = 2
DATASET_OPENCODE_MAX_STEPS = 12
DATASET_OPENCODE_TIMEOUT_SECONDS = 1200
DATASET_SAMPLE_TIMEOUT_SECONDS = 1260
DATASET_COOLDOWN_SECONDS = 20

REQUEST_TIMEOUT_SECONDS = 60
MAX_RETRIES = 0
