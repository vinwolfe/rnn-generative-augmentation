from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_classifier(y_true, y_pred, average="weighted"):
    """Metrics for the results table; always includes macro_f1 since weighted F1 can look flat on imbalanced classes."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
