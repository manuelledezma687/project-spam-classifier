from app.main import SpamClassifier

def test_classifier_initialization():
    """Test: The classifier initializes correctly"""
    ## TO DO


def test_spam_keywords_detection():
    """Test: The model detects common spam keywords"""
    ## TO DO


def test_ham_messages_detection(trained_classifier):
    """Test: The model detects legitimate (ham) messages"""
    # classifier, _, _ = trained_classifier
    # ham_messages = [
    #     "Hi, how are you?",
    #     "Let's meet tomorrow",
    #     "Please review this document"
    # ]
    # predictions = classifier.predict(ham_messages)
    # # ham = 0
    # ham_count = sum(pred == 0 for pred in predictions)
    # assert ham_count >= 2, f"Ham messages misclassified: {predictions}"


