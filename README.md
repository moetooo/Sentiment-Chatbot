# Sentiment Chatbot

A lightweight rule-based chatbot that uses simple NLP techniques to detect user sentiment and track mood changes throughout a conversation.

---

## How to Run

```bash
# Clone the repository
git clone <your-repo-url>
cd sentiment-chatbot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# macOS / Linux
source venv/bin/activate
# Windows
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download required NLTK data (first time only)
python -c "import nltk; nltk.download('vader_lexicon')"

# Run the chatbot
python -m sentiment_chatbot.main

```
## Features Implemented

- Sentiment detection for every user message using VADER.

- Real-time display of sentiment scores during the chat.

- Overall conversation sentiment calculated by averaging compound values.

- Mood progress tracked by comparing early and recent user inputs.

- Final summary generated at the end showing mood shift and overall sentiment.