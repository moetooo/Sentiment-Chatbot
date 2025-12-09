from dataclasses import dataclass
from typing import Dict, List

from nltk.sentiment import SentimentIntensityAnalyzer


@dataclass
class SentimentResult:
    label: str
    scores: Dict[str, float]


class SentimentAnalyzer:
    """
    Wraps VADER sentiment logic for:
    - Single message analysis
    - Overall conversation sentiment
    - Mood trend detection
    """

    def __init__(self) -> None:
        self._analyzer = SentimentIntensityAnalyzer()

    def analyze_text(self, text: str) -> SentimentResult:
        """
        Analyze a single piece of text and return:
        - label: Strong/Moderate/Weak Positive/Negative or Neutral
        - scores: full VADER polarity scores
        """
        scores = self._analyzer.polarity_scores(text)
        compound = scores["compound"]

        # Base polarity
        if compound >= 0.05:
            base = "Positive"
        elif compound <= -0.05:
            base = "Negative"
        else:
            base = "Neutral"

        # Intensity refinement
        if base != "Neutral":
            strength = abs(compound)
            if strength > 0.6:
                label = f"Strong {base}"
            elif strength > 0.3:
                label = f"Moderate {base}"
            else:
                label = f"Weak {base}"
        else:
            label = base

        return SentimentResult(label=label, scores=scores)

    def overall_conversation(self, messages: List[Dict]) -> SentimentResult:
        """
        Compute overall sentiment of the conversation based on USER messages only.
        `messages` is a list of dicts with keys:
        - sender: "user" or "bot"
        - text: message text
        """
        user_texts = [m["text"] for m in messages if m.get("sender") == "user"]

        if not user_texts:
            return SentimentResult(
                label="Neutral",
                scores={"compound": 0.0, "pos": 0.0, "neu": 1.0, "neg": 0.0},
            )

        compounds = []
        for text in user_texts:
            scores = self._analyzer.polarity_scores(text)
            compounds.append(scores["compound"])

        avg_compound = sum(compounds) / len(compounds)

        if avg_compound >= 0.05:
            base = "Positive"
        elif avg_compound <= -0.05:
            base = "Negative"
        else:
            base = "Neutral"

        # For overall we keep it simple: just Positive/Negative/Neutral
        return SentimentResult(
            label=base,
            scores={"compound": avg_compound},
        )

    def sentiment_trend(self, messages: List[Dict]) -> str:
        """
        Detect mood trend:
        - Compare average compound of first 3 vs last 3 user messages
        - Also show distribution of Positive / Negative / Neutral
        """
        user_msgs = [m for m in messages if m.get("sender") == "user"]
        n = len(user_msgs)

        if n < 3:
            return "Not enough data to determine mood trend."

        # First and last slices
        first_slice = user_msgs[: min(3, n)]
        last_slice = user_msgs[max(0, n - 3):]

        def avg_compound(msgs: List[Dict]) -> float:
            if not msgs:
                return 0.0
            vals = [self._analyzer.polarity_scores(m["text"])["compound"] for m in msgs]
            return sum(vals) / len(vals)

        first_avg = avg_compound(first_slice)
        last_avg = avg_compound(last_slice)
        diff = last_avg - first_avg

        if diff > 0.2:
            direction = "Mood improved over the conversation."
        elif diff < -0.2:
            direction = "Mood worsened over the conversation."
        else:
            direction = "Mood stayed relatively stable."

        pos = neg = neu = 0
        for m in user_msgs:
            label = self.analyze_text(m["text"]).label
            if "Positive" in label:
                pos += 1
            elif "Negative" in label:
                neg += 1
            else:
                neu += 1

        total = max(1, pos + neg + neu)
        return (
            f"{direction} "
            f"(Positive: {pos}/{total}, Negative: {neg}/{total}, Neutral: {neu}/{total})."
        )
