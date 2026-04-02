"""
Voting Classifier combining BiLSTM (direction) and CNN (magnitude) predictions.

Implements the voting scheme from Section 3.2 and Figure 4 of:
"Boosting Bitcoin Minute Trend Prediction Using the Separation Index"
(Shahsafdari & Kalhor, 2024, arXiv:2406.17083v2)

The voting classifier checks agreement between the two models:
    - BiLSTM predicts direction: 0 (decrease) or 1 (increase)
    - CNN predicts magnitude class: 0-9 (0-4 = negative change, 5-9 = positive change)

Agreement rules:
    - direction=0 AND magnitude in {0,1,2,3,4} -> match, predict 0 (decrease)
    - direction=1 AND magnitude in {5,6,7,8,9} -> match, predict 1 (increase)
    - Otherwise -> disagreement, prediction discarded
"""

import numpy as np


def voting_classifier(direction_preds, magnitude_preds):
    """
    Combine direction and magnitude predictions using the voting scheme.

    Parameters
    ----------
    direction_preds : array-like of shape (n,)
        BiLSTM predictions: 0 = price decrease, 1 = price increase.
    magnitude_preds : array-like of shape (n,)
        CNN predictions: classes 0-9 where 0-4 represent negative price
        changes and 5-9 represent positive price changes.

    Returns
    -------
    final_preds : np.ndarray of shape (n,)
        Final predictions: 0 (decrease), 1 (increase), or -1 (discarded
        due to disagreement between models).
    match_mask : np.ndarray of shape (n,) bool
        True where both models agree on the direction.
    """
    direction_preds = np.array(direction_preds, dtype=int)
    magnitude_preds = np.array(magnitude_preds, dtype=int)

    n = len(direction_preds)
    final_preds = np.full(n, -1, dtype=int)

    # Match conditions from Figure 4
    decrease_match = (direction_preds == 0) & (magnitude_preds <= 4)
    increase_match = (direction_preds == 1) & (magnitude_preds >= 5)

    match_mask = decrease_match | increase_match

    final_preds[decrease_match] = 0
    final_preds[increase_match] = 1

    return final_preds, match_mask


def compute_voting_accuracy(direction_preds, magnitude_preds, true_labels):
    """
    Compute accuracy of the voting classifier on matched predictions only.

    Only predictions where both models agree are considered. Disagreements
    are filtered out, and accuracy is computed on the remaining subset.

    Parameters
    ----------
    direction_preds : array-like of shape (n,)
        BiLSTM direction predictions (0 or 1).
    magnitude_preds : array-like of shape (n,)
        CNN magnitude class predictions (0-9).
    true_labels : array-like of shape (n,)
        True direction labels (0 = decrease, 1 = increase).

    Returns
    -------
    accuracy : float
        Accuracy on matched predictions. 0.0 if no matches exist.
    match_rate : float
        Fraction of predictions where both models agreed.
    """
    final_preds, match_mask = voting_classifier(direction_preds, magnitude_preds)
    true_labels = np.array(true_labels, dtype=int)

    if not np.any(match_mask):
        return 0.0, 0.0

    matched_preds = final_preds[match_mask]
    matched_labels = true_labels[match_mask]

    accuracy = np.mean(matched_preds == matched_labels)
    match_rate = np.mean(match_mask)

    return float(accuracy), float(match_rate)
