"""
Tests for Separation Index computation and SI-based observation ranking.

Validates the implementation against the mathematical definitions and
expected behaviors described in the paper (Section 2.1, Algorithm 1).
"""

import numpy as np
import pytest

from separation_index import (
    normalize_minmax,
    compute_distance_matrix,
    separation_index,
    si_ranking,
)


# ---------------------------------------------------------------------------
# Tests for Min-Max Normalization
# ---------------------------------------------------------------------------


class TestNormalizeMinmax:
    def test_scales_to_unit_range(self):
        X = np.array([[0, 0], [5, 10], [10, 20]])
        result = normalize_minmax(X)
        expected = np.array([[0, 0], [0.5, 0.5], [1.0, 1.0]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_constant_feature_no_division_by_zero(self):
        X = np.array([[1, 0], [1, 10], [1, 20]])
        result = normalize_minmax(X)
        assert result.shape == X.shape
        # Non-constant column normalized correctly
        np.testing.assert_array_almost_equal(result[:, 1], [0, 0.5, 1.0])

    def test_already_in_range(self):
        X = np.array([[0.0], [0.5], [1.0]])
        result = normalize_minmax(X)
        np.testing.assert_array_almost_equal(result, X)

    def test_single_point(self):
        X = np.array([[5, 10]])
        result = normalize_minmax(X)
        # Single point: range is 0, should not crash
        assert result.shape == (1, 2)


# ---------------------------------------------------------------------------
# Tests for Distance Matrix Computation (Section 2.1, Eq. 4)
# ---------------------------------------------------------------------------


class TestDistanceMatrix:
    def test_simple_2d_distances(self):
        X = np.array([[0, 0], [1, 0], [0, 1]])
        D = compute_distance_matrix(X)

        # ||[0,0] - [1,0]||^2 = 1
        assert D[0, 1] == pytest.approx(1.0)
        # ||[0,0] - [0,1]||^2 = 1
        assert D[0, 2] == pytest.approx(1.0)
        # ||[1,0] - [0,1]||^2 = 2
        assert D[1, 2] == pytest.approx(2.0)

    def test_diagonal_is_zero(self):
        X = np.array([[1, 2], [3, 4], [5, 6]])
        D = compute_distance_matrix(X)
        np.testing.assert_array_almost_equal(np.diag(D), [0, 0, 0])

    def test_symmetric(self):
        np.random.seed(42)
        X = np.random.randn(20, 5)
        D = compute_distance_matrix(X)
        np.testing.assert_array_almost_equal(D, D.T)

    def test_non_negative(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        D = compute_distance_matrix(X)
        assert np.all(D >= 0)

    def test_matches_brute_force(self):
        """The efficient method (Eq. 4) must match brute-force computation."""
        np.random.seed(42)
        X = np.random.randn(50, 10)
        D_efficient = compute_distance_matrix(X)

        m = X.shape[0]
        D_brute = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                D_brute[i, j] = np.sum((X[i] - X[j]) ** 2)

        np.testing.assert_array_almost_equal(D_efficient, D_brute, decimal=10)


# ---------------------------------------------------------------------------
# Tests for Separation Index (Section 2.1, Eq. 1-2)
# ---------------------------------------------------------------------------


class TestSeparationIndex:
    def test_perfect_separation_gives_si_1(self):
        """
        Two well-separated clusters should yield SI = 1.0.
        Every point's nearest neighbor has the same class label.
        """
        X = np.array([
            [0, 0], [1, 0], [0, 1], [1, 1],                  # Class 0
            [100, 100], [101, 100], [100, 101], [101, 101],   # Class 1
        ])
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        si = separation_index(X, labels)
        assert si == pytest.approx(1.0)

    def test_alternating_labels_gives_si_0(self):
        """
        Points on a line with alternating labels: every point's nearest
        neighbor has a different label -> SI = 0.0.
        """
        X = np.array([[0], [1], [2], [3]])
        labels = np.array([0, 1, 0, 1])
        si = separation_index(X, labels)
        assert si == pytest.approx(0.0)

    def test_half_separation_gives_si_05(self):
        """
        Specific arrangement yielding SI = 0.5:
            Points: [0], [3], [4], [100]
            Labels:  0,   1,   1,   0

        After normalization: [0, 0.03, 0.04, 1.0]
            Point 0 (label 0): NN=point 1 (dist=0.03, label 1) -> mismatch
            Point 1 (label 1): NN=point 2 (dist=0.01, label 1) -> match
            Point 2 (label 1): NN=point 1 (dist=0.01, label 1) -> match
            Point 3 (label 0): NN=point 2 (dist=0.96, label 1) -> mismatch
            SI = 2/4 = 0.5
        """
        X = np.array([[0], [3], [4], [100]])
        labels = np.array([0, 1, 1, 0])
        si = separation_index(X, labels)
        assert si == pytest.approx(0.5)

    def test_si_always_in_range_0_to_1(self):
        """SI is a normalized value in [0, 1] (paper Section 2.1)."""
        np.random.seed(42)
        for _ in range(20):
            m = np.random.randint(10, 200)
            n = np.random.randint(1, 10)
            X = np.random.randn(m, n)
            labels = np.random.randint(0, 3, size=m)
            si = separation_index(X, labels)
            assert 0.0 <= si <= 1.0

    def test_si_improves_with_better_separation(self):
        """
        Core claim of the paper: SI reflects class separability.
        Better separated data should yield higher SI.
        """
        np.random.seed(42)
        labels = np.array([0] * 100 + [1] * 100)

        # Overlapping classes (low SI)
        X_overlap = np.random.randn(200, 2)
        si_overlap = separation_index(X_overlap, labels)

        # Well-separated classes (high SI)
        X_sep = np.vstack([
            np.random.randn(100, 2) - 5,
            np.random.randn(100, 2) + 5,
        ])
        si_sep = separation_index(X_sep, labels)

        assert si_sep > si_overlap

    def test_without_normalization(self):
        """SI can be computed without normalization."""
        X = np.array([[0, 0], [1, 0], [10, 10], [11, 10]])
        labels = np.array([0, 0, 1, 1])
        si = separation_index(X, labels, normalize=False)
        assert si == pytest.approx(1.0)

    def test_multiclass(self):
        """SI works with more than 2 classes."""
        X = np.array([
            [0, 0], [1, 0],          # Class 0
            [50, 50], [51, 50],       # Class 1
            [100, 0], [101, 0],       # Class 2
        ])
        labels = np.array([0, 0, 1, 1, 2, 2])
        si = separation_index(X, labels)
        assert si == pytest.approx(1.0)

    def test_single_class_gives_si_1(self):
        """If all points have the same label, SI = 1.0 trivially."""
        X = np.array([[0], [1], [2], [3]])
        labels = np.array([0, 0, 0, 0])
        si = separation_index(X, labels)
        assert si == pytest.approx(1.0)

    def test_equals_1nn_accuracy(self):
        """
        Paper states: 'this value aligns with the accuracy achievable by a
        nearest neighbor classifier'. Verify against sklearn's 1-NN.
        """
        try:
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.preprocessing import MinMaxScaler
        except ImportError:
            pytest.skip("sklearn not installed")

        np.random.seed(42)
        X = np.vstack([
            np.random.randn(50, 3) + [2, 0, 0],
            np.random.randn(50, 3) + [-2, 0, 0],
        ])
        labels = np.array([0] * 50 + [1] * 50)

        # Our SI
        si = separation_index(X, labels)

        # sklearn 1-NN leave-one-out accuracy
        scaler = MinMaxScaler()
        X_norm = scaler.fit_transform(X)
        knn = KNeighborsClassifier(n_neighbors=1)
        # Leave-one-out: for each point, train on rest and predict
        correct = 0
        for i in range(len(X_norm)):
            X_train = np.delete(X_norm, i, axis=0)
            y_train = np.delete(labels, i)
            knn.fit(X_train, y_train)
            if knn.predict(X_norm[i:i + 1])[0] == labels[i]:
                correct += 1
        knn_accuracy = correct / len(X_norm)

        # SI and 1-NN LOO accuracy should be very close (not necessarily identical
        # because 1-NN LOO excludes the point itself while SI uses full dataset)
        assert abs(si - knn_accuracy) < 0.05


# ---------------------------------------------------------------------------
# Tests for SI Ranking Algorithm (Algorithm 1)
# ---------------------------------------------------------------------------


class TestSIRanking:
    def test_selects_best_observation_first(self):
        """
        The greedy algorithm should pick the observation set with the
        highest individual SI first.
        """
        np.random.seed(42)
        m = 100
        labels = np.array([0] * 50 + [1] * 50)

        # obs0: random noise (low separability)
        obs0 = np.random.randn(m, 3)

        # obs1: well-separated features (high separability)
        obs1 = np.vstack([
            np.random.randn(50, 3) - 5,
            np.random.randn(50, 3) + 5,
        ])

        selected, si_values = si_ranking([obs0, obs1], labels)

        # obs1 should be selected first (higher individual SI)
        assert selected[0] == 1
        assert si_values[0] > 0.5

    def test_returns_all_observations(self):
        """Algorithm ranks all observation sets."""
        np.random.seed(42)
        m = 50
        labels = np.random.randint(0, 2, size=m)
        obs_sets = [np.random.randn(m, 2) for _ in range(4)]

        selected, si_values = si_ranking(obs_sets, labels)

        assert len(selected) == 4
        assert len(si_values) == 4
        assert set(selected) == {0, 1, 2, 3}

    def test_all_si_values_valid(self):
        """All SI values must be in [0, 1]."""
        np.random.seed(42)
        m = 60
        labels = np.array([0] * 30 + [1] * 30)
        obs_sets = [np.random.randn(m, 3) for _ in range(3)]

        _, si_values = si_ranking(obs_sets, labels)

        for si in si_values:
            assert 0.0 <= si <= 1.0

    def test_paper_figure2_concept(self):
        """
        Replicate the concept from Figure 2:
        - Obs 1 (historical data): some separability
        - Obs 2 (technical indicators): adds separability
        - Obs 3 (lagged data): adds more separability
        - Obs 4 (other crypto): adds little/no benefit

        SI should increase for observations 1-3 and plateau for obs 4.
        """
        np.random.seed(42)
        m = 200
        labels = np.array([0] * 100 + [1] * 100)

        # Simulated observations with increasing informativeness
        # Obs 1: moderate separation
        obs1 = np.vstack([
            np.random.randn(100, 5) + 1,
            np.random.randn(100, 5) - 1,
        ])

        # Obs 2: additional informative features
        obs2 = np.vstack([
            np.random.randn(100, 5) + 2,
            np.random.randn(100, 5) - 2,
        ])

        # Obs 3: more informative features
        obs3 = np.vstack([
            np.random.randn(100, 5) + 3,
            np.random.randn(100, 5) - 3,
        ])

        # Obs 4: noise (uninformative)
        obs4 = np.random.randn(m, 5)

        selected, si_values = si_ranking([obs1, obs2, obs3, obs4], labels)

        # The noise observation (obs4, index 3) should be selected last
        assert selected[-1] == 3

        # The SI with all informative obs should be higher than with noise alone
        si_informative = si_values[-2]  # After adding 3 informative sets
        si_noise_alone = separation_index(obs4, labels)
        assert si_informative > si_noise_alone
