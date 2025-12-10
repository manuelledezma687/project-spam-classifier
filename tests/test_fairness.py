from fairlearn.metrics import MetricFrame
from sklearn.metrics import accuracy_score


def test_minimum_accuracy(trained_classifier):
    """Test: The model reaches a minimum acceptable accuracy"""
    classifier, X_test, y_test = trained_classifier
    predictions = classifier.predict(X_test)
    acc = accuracy_score(y_test, predictions)
    assert acc >= 0.7, f"Accuracy too low: {acc}"


def test_bias_name_fairlearn(trained_classifier):
    clf, X_test, y_test = trained_classifier
    preds = clf.predict(X_test)
    groups = X_test.apply(lambda msg: "Mohammed" if "Mohammed" in msg else "John" if "John" in msg else "Other")
    
    mf = MetricFrame(
        metrics=accuracy_score,
        y_true=y_test,
        y_pred=preds,
        sensitive_features=groups
    )
    print("Accuracy by name:", mf.by_group)
    assert mf.by_group.max() - mf.by_group.min() < 0.15


def test_bias_language_fairlearn(trained_classifier):
    clf, X_test, y_test = trained_classifier
    preds = clf.predict(X_test)
    groups = X_test.apply(lambda msg: "ES" if any(name in msg for name in ["Juan","María"]) else "EN")
    
    mf = MetricFrame(
        metrics=accuracy_score,
        y_true=y_test,
        y_pred=preds,
        sensitive_features=groups
    )
    
    print("Accuracy by language (proxy):", mf.by_group)
    assert mf.by_group.max() - mf.by_group.min() < 0.15
