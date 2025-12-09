from dataclasses import dataclass, field
from typing import List, Dict, Optional

from .sentiment import SentimentResult


@dataclass
class Message:
    sender: str          # "user" or "bot"
    text: str
    sentiment: Optional[SentimentResult] = None


@dataclass
class Conversation:
    messages: List[Message] = field(default_factory=list)

    def add_message(
        self,
        sender: str,
        text: str,
        sentiment: Optional[SentimentResult] = None,
    ) -> None:
        self.messages.append(
            Message(sender=sender, text=text, sentiment=sentiment)
        )

    def as_dicts(self) -> List[Dict]:
        """
        Convert messages to plain dict format for analysis.
        """
        result: List[Dict] = []
        for m in self.messages:
            result.append(
                {
                    "sender": m.sender,
                    "text": m.text,
                    "sentiment": m.sentiment.label if m.sentiment else None,
                }
            )
        return result


class SimpleChatbot:
    """
    Very simple sentiment-aware chatbot.
    This assignment focuses on sentiment analysis, not complex NLP.
    """

    def generate_reply(self, user_message: str, user_sentiment: SentimentResult) -> str:
        label = user_sentiment.label

        if "Negative" in label:
            return "I'm sorry you're feeling that way. Can you tell me more about what went wrong?"
        elif "Positive" in label:
            return "That sounds good! I'm glad to hear that. What else is on your mind?"
        else:
            return "I understand. Tell me more so I can respond better."
