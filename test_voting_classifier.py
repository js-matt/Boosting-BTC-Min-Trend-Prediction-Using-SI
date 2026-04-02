"""
Tests for Voting Classifier.

Validates the voting scheme from Section 3.2 and Figure 4 of the paper:
- BiLSTM (direction: 0=decrease, 1=increase)
- CNN (magnitude: classes 0-4 negative, 5-9 positive)
- Agreement required for prediction to be retained

Paper results (Table 3):
    - BiLSTM accuracy: 78.14%
    - CNN accuracy: 79.72%
    - Voting Classifier max in 15 runs: 83.70%
    - Voting Classifier average in 15 runs: 80.23%
"""

import numpy as np
import pytest

from voting_classifier import voting_classifier, compute_voting_accuracy


# ---------------------------------------------------------------------------
# Tests for Voting Classifier Logic (Figure 4)
# ---------------------------------------------------------------------------


class TestVotingClassifier:
    def test_decrease_agreement(self):
        """Direction=0 with magnitude class 0-4 -> agree, predict 0."""
        direction = np.array([0, 0, 0, 0, 0])
        magnitude = np.array([0, 1, 2, 3, 4])
        preds, mask = voting_classifier(direction, magnitude)

        assert np.all(preds == 0)
        assert np.all(mask)

    def test_increase_agreement(self):
        """Direction=1 with magnitude class 5-9 -> agree, predict 1."""
        direction = np.array([1, 1, 1, 1, 1])
        magnitude = np.array([5, 6, 7, 8, 9])
        preds, mask = voting_classifier(direction, magnitude)

        assert np.all(preds == 1)
        assert np.all(mask)

    def test_disagreement_discarded(self):
        """When models disagree, prediction is -1 (discarded)."""
        direction = np.array([0, 1])
        magnitude = np.array([5, 2])  # 0->5 mismatch, 1->2 mismatch
        preds, mask = voting_classifier(direction, magnitude)

        assert np.all(preds == -1)
        assert not np.any(mask)

    def test_mixed_agreement_and_disagreement(self):
        """Mix of matching and mismatching predictions."""
        direction = np.array([0, 1, 0, 1])
        magnitude = np.array([2, 7, 8, 1])

        preds, mask = voting_classifier(direction, magnitude)

        # 0->2: match (decrease), predict 0
        assert preds[0] == 0 and mask[0]
        # 1->7: match (increase), predict 1
        assert preds[1] == 1 and mask[1]
        # 0->8: mismatch (direction=decrease but magnitude=positive)
        assert preds[2] == -1 and not mask[2]
        # 1->1: mismatch (direction=increase but magnitude=negative)
        assert preds[3] == -1 and not mask[3]

    def test_boundary_classes_4_and_5(self):
        """
        Classes 4 and 5 are the boundary between negative and positive
        magnitude changes. Test exact boundary behavior.
        """
        direction = np.array([0, 0, 1, 1])
        magnitude = np.array([4, 5, 4, 5])
        preds, mask = voting_classifier(direction, magnitude)

        # 0->4: match (class 4 is in negative range)
        assert preds[0] == 0 and mask[0]
        # 0->5: mismatch (class 5 is positive, direction is decrease)
        assert preds[1] == -1 and not mask[1]
        # 1->4: mismatch (class 4 is negative, direction is increase)
        assert preds[2] == -1 and not mask[2]
        # 1->5: match (class 5 is in positive range)
        assert preds[3] == 1 and mask[3]

    def test_all_decrease_magnitudes(self):
        """All magnitude classes 0-4 should match with direction=0."""
        for mag_class in range(5):
            preds, mask = voting_classifier(
                np.array([0]), np.array([mag_class])
            )
            assert preds[0] == 0, f"Class {mag_class} should match direction 0"
            assert mask[0]

    def test_all_increase_magnitudes(self):
        """All magnitude classes 5-9 should match with direction=1."""
        for mag_class in range(5, 10):
            preds, mask = voting_classifier(
                np.array([1]), np.array([mag_class])
            )
            assert preds[0] == 1, f"Class {mag_class} should match direction 1"
            assert mask[0]

    def test_empty_input(self):
        """Handle empty arrays gracefully."""
        preds, mask = voting_classifier(np.array([]), np.array([]))
        assert len(preds) == 0
        assert len(mask) == 0


# ---------------------------------------------------------------------------
# Tests for Voting Accuracy Computation
# ---------------------------------------------------------------------------


class TestVotingAccuracy:
    def test_perfect_accuracy(self):
        """All predictions match and are correct."""
        direction = np.array([0, 1, 0, 1])
        magnitude = np.array([2, 7, 3, 8])
        true_labels = np.array([0, 1, 0, 1])

        acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )
        assert acc == pytest.approx(1.0)
        assert match_rate == pytest.approx(1.0)

    def test_zero_accuracy_all_wrong(self):
        """All predictions match but are all incorrect."""
        direction = np.array([0, 1])
        magnitude = np.array([2, 7])
        true_labels = np.array([1, 0])  # Opposite of predictions

        acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )
        assert acc == pytest.approx(0.0)
        assert match_rate == pytest.approx(1.0)

    def test_partial_accuracy(self):
        """Half correct, half incorrect among matched predictions."""
        direction = np.array([0, 1, 0, 1])
        magnitude = np.array([2, 7, 3, 8])
        true_labels = np.array([0, 0, 0, 0])  # First and third correct

        acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )
        assert acc == pytest.approx(0.5)
        assert match_rate == pytest.approx(1.0)

    def test_no_matches_returns_zero(self):
        """When no predictions match, accuracy and match_rate are 0."""
        direction = np.array([0, 1])
        magnitude = np.array([5, 2])
        true_labels = np.array([0, 1])

        acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )
        assert acc == pytest.approx(0.0)
        assert match_rate == pytest.approx(0.0)

    def test_partial_match_rate(self):
        """Only some predictions are matched; accuracy on matched subset."""
        direction = np.array([0, 1, 0, 1])
        magnitude = np.array([2, 7, 8, 1])  # First two match, last two don't
        true_labels = np.array([0, 1, 0, 1])

        acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )
        assert acc == pytest.approx(1.0)  # Both matched predictions are correct
        assert match_rate == pytest.approx(0.5)  # 2 out of 4 matched

    def test_voting_boosts_accuracy(self):
        """
        Paper Table 3 shows the voting classifier (80.23-83.70%) outperforms
        individual models (BiLSTM 78.14%, CNN 79.72%).

        Simulate models with correlated errors (both models struggle on the
        same hard examples, as happens in practice) and verify the voting
        mechanism boosts accuracy on the retained subset.
        """
        np.random.seed(42)
        n = 10000
        true_labels = np.random.randint(0, 2, size=n)

        # Simulate correlated errors: ~15% of samples are "hard" and both
        # models tend to get wrong; remaining errors are independent.
        hard_mask = np.random.rand(n) < 0.15

        # BiLSTM (~78% accuracy)
        direction = true_labels.copy()
        # Hard samples: both models flip
        direction[hard_mask] = 1 - direction[hard_mask]
        # Additional independent BiLSTM errors (~8% of non-hard samples)
        non_hard = np.where(~hard_mask)[0]
        extra_errors = np.random.choice(
            non_hard, size=int(len(non_hard) * 0.08), replace=False
        )
        direction[extra_errors] = 1 - direction[extra_errors]
        bilstm_acc = np.mean(direction == true_labels)

        # CNN (~80% accuracy on magnitude direction)
        magnitude = np.where(
            true_labels == 0,
            np.random.randint(0, 5, size=n),
            np.random.randint(5, 10, size=n),
        )
        # Hard samples: flip magnitude direction
        magnitude[hard_mask] = 9 - magnitude[hard_mask]
        # Additional independent CNN errors (~7% of non-hard samples)
        extra_errors2 = np.random.choice(
            non_hard, size=int(len(non_hard) * 0.07), replace=False
        )
        magnitude[extra_errors2] = 9 - magnitude[extra_errors2]

        voting_acc, match_rate = compute_voting_accuracy(
            direction, magnitude, true_labels
        )

        # Voting classifier should achieve higher accuracy than individual models
        # by filtering out cases where models disagree
        assert voting_acc > bilstm_acc, (
            f"Voting accuracy ({voting_acc:.4f}) should exceed "
            f"BiLSTM accuracy ({bilstm_acc:.4f})"
        )
        assert 0.0 < match_rate < 1.0  # Some predictions filtered

    def test_paper_table3_concept(self):
        """
        Table 3 results:
            BiLSTM: 78.14%
            CNN: 79.72%
            Voting Classifier Max. in 15 runs: 83.70%
            Voting Classifier Ave. in 15 runs: 80.23%

        Simulate 15 runs with correlated model errors (both models fail on
        the same ~15% "hard" examples, as happens with real Bitcoin data)
        to reproduce the paper's claim that the voting classifier achieves
        ~80% average accuracy and ~83% max accuracy over 15 runs.
        """
        np.random.seed(123)
        n = 5000
        accuracies = []

        for run in range(15):
            true_labels = np.random.randint(0, 2, size=n)

            # ~15% hard samples where both models err (correlated errors)
            hard_rate = 0.14 + np.random.uniform(-0.02, 0.02)
            hard_mask = np.random.rand(n) < hard_rate

            # BiLSTM (~78% accuracy): hard errors + ~8% independent errors
            direction = true_labels.copy()
            direction[hard_mask] = 1 - direction[hard_mask]
            non_hard = np.where(~hard_mask)[0]
            indep_rate = 0.08 + np.random.uniform(-0.02, 0.02)
            extra = np.random.choice(
                non_hard, size=int(len(non_hard) * indep_rate), replace=False
            )
            direction[extra] = 1 - direction[extra]

            # CNN (~80% accuracy): hard errors + ~7% independent errors
            magnitude = np.where(
                true_labels == 0,
                np.random.randint(0, 5, size=n),
                np.random.randint(5, 10, size=n),
            )
            magnitude[hard_mask] = 9 - magnitude[hard_mask]
            indep_rate2 = 0.07 + np.random.uniform(-0.02, 0.02)
            extra2 = np.random.choice(
                non_hard, size=int(len(non_hard) * indep_rate2), replace=False
            )
            magnitude[extra2] = 9 - magnitude[extra2]

            acc, _ = compute_voting_accuracy(direction, magnitude, true_labels)
            accuracies.append(acc)

        max_acc = max(accuracies)
        avg_acc = np.mean(accuracies)

        # Paper Table 3: Ave = 80.23%, Max = 83.70%
        # With correlated errors, the voting mechanism filters independent
        # disagreements but hard examples (where both models agree on
        # the wrong answer) pass through, bringing accuracy to ~80%.
        assert 0.78 < avg_acc < 0.85, (
            f"Average voting accuracy {avg_acc:.2%} should be near 80.23% "
            f"(paper Table 3)"
        )
        assert max_acc > avg_acc, "Max should exceed average across runs"
        assert max_acc > 0.80, (
            f"Max voting accuracy {max_acc:.2%} should exceed 80% "
            f"(paper reports 83.70%)"
        )
