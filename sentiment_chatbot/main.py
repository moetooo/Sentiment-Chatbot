from typing import NoReturn

from .sentiment import SentimentAnalyzer
from .chatbot import Conversation, SimpleChatbot


QUIT_COMMANDS = {"quit", "exit", "q"}


def print_per_message_summary(convo: Conversation) -> None:
    """
    Tier 2 enhancement:
    Print a summary of each user message with its sentiment.
    """
    print("\nPer-message sentiment (user messages only):")
    print("-" * 60)

    idx = 1
    for msg in convo.messages:
        if msg.sender != "user":
            continue

        if msg.sentiment is not None:
            label = msg.sentiment.label
            compound = msg.sentiment.scores.get("compound", 0.0)
        else:
            label = "N/A"
            compound = 0.0

        print(f"{idx}. \"{msg.text}\"")
        print(f"   → Sentiment: {label} (compound={compound:.3f})")
        idx += 1

    if idx == 1:
        print("No user messages found.")


def run_chat() -> NoReturn:
    print("Chatbot with Sentiment Analysis")
    print("Type 'quit' or 'exit' to finish.\n")

    sentiment_analyzer = SentimentAnalyzer()
    bot = SimpleChatbot()
    convo = Conversation()

    while True:
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() in QUIT_COMMANDS:
            print("\nEnding conversation...\n")
            break

        # Tier 2: per-message sentiment while chatting
        user_sentiment = sentiment_analyzer.analyze_text(user_input)
        convo.add_message(sender="user", text=user_input, sentiment=user_sentiment)

        print(
            f"  → Sentiment: {user_sentiment.label} "
            f"(compound={user_sentiment.scores['compound']:.3f})"
        )

        bot_reply = bot.generate_reply(user_input, user_sentiment)
        convo.add_message(sender="bot", text=bot_reply)
        print(f"Bot: {bot_reply}\n")

    # Tier 2: summary of all user messages + sentiment
    print_per_message_summary(convo)

    # Tier 1: overall conversation sentiment
    overall = sentiment_analyzer.overall_conversation(convo.as_dicts())
    print("\nFinal Output:")
    print(
        f"Overall conversation sentiment: {overall.label} "
        f"(compound={overall.scores['compound']:.3f})"
    )

    # Tier 2: mood trend
    trend = sentiment_analyzer.sentiment_trend(convo.as_dicts())
    print(f"Mood trend: {trend}")


def main() -> None:
    run_chat()


if __name__ == "__main__":
    main()
