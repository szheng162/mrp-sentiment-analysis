from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


MODEL_NAME = "textattack/bert-base-uncased-SST-2"


def normalize_label(label: str) -> str:
    label = label.upper()
    if label in {"POSITIVE", "LABEL_1"}:
        return "positive"
    if label in {"NEGATIVE", "LABEL_0"}:
        return "negative"
    return label.lower()


def confidence_level(score: float) -> str:
    if score >= 0.99:
        return "high"
    if score >= 0.90:
        return "medium"
    return "low"


def main() -> None:
    # Load a pretrained BERT model for sentiment analysis.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    classifier = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
    )

    # Example English reviews for the demo.
    reviews = [
        "I really enjoyed this movie. The story was engaging and the acting was excellent.",
        "The product arrived late and stopped working after two days.",
        "The app is simple, useful, and saves me a lot of time.",
        "The lecture was confusing and the slides were poorly organized.",
        "This restaurant was amazing. I would definitely come back again.",
        "I do not recommend this laptop because the battery dies too quickly.",
        "The book started slowly, but the ending was satisfying.",
        "The service was not terrible, but it was not impressive either.",
        "The movie was okay. It had some good moments, but it was a bit too long.",
        "This phone is fine for basic use, although I expected better performance.",
        "I am not sure how I feel about this update. Some parts are better, some are worse.",
    ]

    results = classifier(reviews)

    print("Sentiment Analysis Demo\n")
    for index, (review, result) in enumerate(zip(reviews, results), start=1):
        label = normalize_label(result["label"])
        score = result["score"]

        print(f"Example {index}")
        print(f"Text: {review}")
        print(f"Label: {label}")
        print(f"Confidence: {score:.4f}")
        print(f"Confidence level: {confidence_level(score)}")
        print("-" * 60)


if __name__ == "__main__":
    main()