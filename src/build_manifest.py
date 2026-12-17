"""Write a deterministic, split-aware measurement manifest without editing data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pronostia_pipeline import LEARNING_BEARINGS, TEST_BEARINGS, list_bearing_measurements


def build_manifest(dataset_root: Path) -> dict:
    entries = []
    for split, bearings in (("Learning_set", LEARNING_BEARINGS), ("Full_Test_Set", TEST_BEARINGS)):
        for bearing in bearings:
            for path in list_bearing_measurements(dataset_root, split, bearing):
                entries.append({"split": split, "bearing": bearing, "snapshot_index": int(path.stem[-5:]),
                                "elapsed_seconds": (int(path.stem[-5:]) - 1) * 10,
                                "acceleration_path": path.relative_to(dataset_root).as_posix()})
    return {"format_version": 1,
            "policy": {"development": "Learning_set only; six LOBO folds", "final_test": "Full_Test_Set only; held out from fitting, selection and tuning",
                       "test_set_view": "excluded to avoid duplicate/truncated evaluation view", "temperature": "parsed separately; excluded from model predictors"},
            "entries": entries}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("phm-ieee-2012-data-challenge-dataset-master"))
    parser.add_argument("--output", type=Path, default=Path("dataset_audit/measurement_manifest.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite existing file: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(args.dataset_root.resolve())
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest['entries'])} manifest entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
