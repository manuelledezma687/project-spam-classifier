from app.main import SpamClassifier

def test_classifier_initialization():
    """Test: The classifier initializes correctly"""
    clf = SpamClassifier()
    assert clf.model is not None
    assert clf.vectorizer is not None
    assert clf.is_trained == False


def test_spam_keywords_detection(trained_classifier):
    """Test: The model detects common spam keywords"""
    classifier, _, _ = trained_classifier
    spam_messages = [
        "Win free money now!",
        "Click here for prize",
        "Congratulations you won"
    ]
    predictions = classifier.predict(spam_messages)
    
    # spam = 1
    spam_count = sum(pred == 1 for pred in predictions)
    assert spam_count >= 2, f"Spam keywords not detected properly: {predictions}"


def test_ham_messages_detection(trained_classifier):
    """Test: The model detects legitimate (ham) messages"""
    classifier, _, _ = trained_classifier
    ham_messages = [
        "Hi, how are you?",
        "Let's meet tomorrow",
        "Please review this document"
    ]
    predictions = classifier.predict(ham_messages)
    # ham = 0
    ham_count = sum(pred == 0 for pred in predictions)
    assert ham_count >= 2, f"Ham messages misclassified: {predictions}"


