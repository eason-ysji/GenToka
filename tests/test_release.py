"""Regression checks for the two public recipes, window metrics and checkpoint selection."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mmt.checkpoints.io import resolve_checkpoint_dir
from scripts_mast.paper_recipe import TASKS, get_recipe
from scripts_mast.mast_utils.disruption_prediction.evaluator import paper_window_metrics


class ReleaseTests(unittest.TestCase):
    """Check release behavior using packaged assets and small in-memory examples.

    The manifest check covers both bytes and membership. The recipe test checks
    the effective settings for each task. The checkpoint and metric cases use
    small fixtures so failures can be reproduced without a trained model.
    """
    def test_codec_manifest_matches_packaged_files(self):
        root = Path(__file__).resolve().parents[1]
        codec_dir = root / "paper_assets" / "codecs"
        manifest = codec_dir / "SHA256SUMS.csv"
        with manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        listed = [row["path"] for row in rows]
        files = {p.relative_to(root).as_posix() for p in codec_dir.rglob("*") if p.is_file() and p != manifest}
        # A valid hash for every listed file would still miss an unlisted index or normalizer.
        self.assertCountEqual(listed, files)
        for row in rows:
            with self.subTest(path=row["path"]):
                digest = hashlib.sha256((root / row["path"]).read_bytes()).hexdigest()
                self.assertEqual(digest, row["sha256"])

    def test_default_and_paper_stage_rates(self):
        """Check the task-dependent batch sizes and which group is frozen in each stage."""
        self.assertEqual(get_recipe("pretrain")["batch_size"], 512)
        self.assertEqual(get_recipe("pretrain", profile="paper-large")["batch_size"], 2048)
        self.assertEqual(len(TASKS), 20)
        for task in TASKS:
            standard = get_recipe("finetune", task)
            paper = get_recipe("finetune", task, "paper-large")
            group4 = task.startswith("task_4-")
            self.assertEqual(standard["batch_size"], 256 if group4 or task == "task_3-2" else 512)
            self.assertEqual(paper["batch_size"], 1024 if group4 else 2048)
            # Batch size and learning rates vary by profile. Both use the same stage transitions.
            for recipe in (standard, paper):
                first, second = recipe["stages"]
                self.assertEqual((first["epochs"], second["epochs"]), (25, 75))
                self.assertEqual(first["lr"]["backbone"], 0)
                self.assertEqual(second["lr"]["token_encoder"], 0)
                self.assertEqual(second["backbone_warmup_epochs"], 6)
        self.assertEqual(get_recipe("finetune", "6-3")["stages"][1]["lr"]["backbone"], 5e-4)
        self.assertEqual(get_recipe("finetune", "6-3", "paper-large")["stages"][1]["lr"]["backbone"], 7.5e-4)

    def test_latest_selection(self):
        """Create each checkpoint directory separately to exercise selection and missing-state behavior."""
        with TemporaryDirectory() as run:
            checkpoints = Path(run) / "checkpoints"
            best = checkpoints / "best"
            latest = checkpoints / "latest"
            best.mkdir(parents=True)
            self.assertIsNone(resolve_checkpoint_dir(run))
            latest.mkdir()
            self.assertEqual(resolve_checkpoint_dir(run), str(latest))
            self.assertEqual(resolve_checkpoint_dir(run, prefer="best"), str(best))

    def test_risk_thresholds_are_inclusive_and_scores_are_continuous(self):
        """Exercise a label at 0.5 and a score at 0.4 in the same three-window fixture.

        The two positive windows both outrank the negative, giving AUROC 1.
        Only one of them reaches the decision threshold, giving F1 of 2/3.
        A separate one-class example exercises the undefined AUROC result.
        """
        result = paper_window_metrics(np.array([0.5, 0.49, 0.9]), np.array([0.4, -0.1, 0.39]))
        self.assertEqual(result, {"windows": 3, "positive_windows": 2, "auroc": 1.0, "f1": 2 / 3})
        one_class = paper_window_metrics(np.array([0.0]), np.array([0.3]))
        self.assertIsNone(one_class["auroc"])
        self.assertEqual(one_class["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
