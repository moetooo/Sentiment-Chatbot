from sentiment_chatbot.sentiment import SentimentAnalyzer


def test_simple_positive():
    analyzer = SentimentAnalyzer()
    res = analyzer.analyze_text("I love this, it's amazing!")
    assert "Positive" in res.label


def test_simple_negative():
    analyzer = SentimentAnalyzer()
    res = analyzer.analyze_text("This is terrible and I hate it.")
    assert "Negative" in res.label
