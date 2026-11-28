"""RAG retrieval: find the knowledge base doc that best matches a message.

Method (topic + keyword, no embeddings):
  1. Guess the message topic by counting topic keywords in the message.
  2. Score every doc: shared words with the message, plus a bonus if the doc
     has the guessed topic.
  3. Return the doc with the highest score, with its doc_id.

Example: "My parcel is late and tracking has not moved"
  topic words: parcel, late, tracking -> topic "delivery"
  best doc: KB-002 "Late or missing parcels" (delivery topic + shares "tracking")
"""

import csv
import re
from functools import lru_cache

from app.config import DATA_DIR

# Words that point to a topic. Keep them lowercase.
TOPIC_KEYWORDS = {
    "delivery": {"parcel", "parcels", "package", "courier", "delivery", "deliver", "delivered", "tracking",
                 "track", "shipping", "ship", "shipped", "arrived", "arrive", "arrives", "driver", "dispatch",
                 "dispatched", "depot", "locker", "late", "transit", "doorstep", "door", "neighbour", "van"},
    "pricing": {"price", "prices", "cost", "costs", "fee", "fees", "charge", "charged", "charging", "discount",
                "coupon", "voucher", "sale", "deal", "cheap", "cheaper", "expensive", "tax", "membership",
                "subscription", "pay", "paid", "paying", "payment", "bundle", "value", "checkout", "billed",
                "promo", "bargain", "currency", "instalment", "instalments"},
    "refund": {"refund", "refunds", "refunded", "refunding", "return", "returns", "returned", "returning",
               "exchange", "credit", "money", "label", "receipt"},
    "account": {"account", "accounts", "login", "log", "logged", "password", "reset", "email", "emails", "app",
                "profile", "settings", "locked", "sign", "verification", "username", "notifications", "passkey",
                "hacked", "security", "wishlist", "unsubscribed", "code", "codes"},
    "product_quality": {"quality", "broke", "broken", "fabric", "size", "sizes", "colour", "leaks", "leak",
                        "cracked", "battery", "warranty", "material", "wash", "washes", "washed", "fits", "fit",
                        "stitching", "zip", "faded", "shrank", "made", "sturdy", "solid", "works", "stopped",
                        "handle", "comfortable", "soft", "waterproof", "flickers", "wobbles"},
}

TOPIC_BONUS = 3  # a doc in the guessed topic gets this many extra points

# When no keyword matches, the message is most often about a product
# ("Keyboard feels great to type on"). Measured on the train split: 88 of 155.
DEFAULT_TOPIC = "product_quality"

# Common words that carry no meaning for matching.
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for", "with", "by", "from", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that", "my", "me", "i", "you", "your", "we", "our",
    "they", "them", "can", "do", "does", "did", "not", "no", "so", "very", "just", "have", "has", "had", "after",
    "before", "how", "what", "when", "where", "will", "would", "there", "as", "up", "out", "all", "any", "more",
}


def words(text):
    """Lowercase words without punctuation or stopwords, as a set."""
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS}


@lru_cache(maxsize=1)
def load_knowledge_base():
    with open(DATA_DIR / "knowledge_base.csv", newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def guess_topic(text):
    """Return the topic with the most keyword hits, or DEFAULT_TOPIC if no keyword matches."""
    message_words = words(text)
    hits = {topic: len(message_words & keywords) for topic, keywords in TOPIC_KEYWORDS.items()}
    best_topic = max(hits, key=hits.get)  # on a tie, the first topic in TOPIC_KEYWORDS wins
    return best_topic if hits[best_topic] > 0 else DEFAULT_TOPIC


def retrieve(text):
    """Return the best doc for the message as a dict with doc_id, title, text, topic, plus
    guessed_topic and score."""
    topic = guess_topic(text)
    message_words = words(text)
    best_doc, best_score = None, -1
    for doc in load_knowledge_base():
        score = len(message_words & words(doc["title"] + " " + doc["text"]))
        if doc["topic"] == topic:
            score += TOPIC_BONUS
        if score > best_score:  # strict ">" keeps the first doc on a tie, so results are stable
            best_doc, best_score = doc, score
    return {**best_doc, "guessed_topic": topic, "score": best_score}
