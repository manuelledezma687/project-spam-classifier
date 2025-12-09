import pytest
import pandas as pd
from app.main import SpamClassifier
from sklearn.model_selection import train_test_split

@pytest.fixture
def sample_data():
    """Fixture with sample data loaded from CSV"""
    data = pd.read_csv("spam.csv", encoding="utf-8") 
    assert 'message' in data.columns, "The CSV must contain a 'message' column"
    assert 'label' in data.columns, "The CSV must contain a 'label' column"
    return data


@pytest.fixture
def trained_classifier(sample_data):
    """Fixture with a pre-trained SpamClassifier"""
    X_train, X_test, y_train, y_test = train_test_split(
        sample_data['message'], 
        sample_data['label'], 
        test_size=0.3, 
        random_state=42,
        stratify=sample_data['label'] 
    )
    
    classifier = SpamClassifier()
    classifier.train(X_train, y_train)
    
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    
    return classifier, X_test, y_test
