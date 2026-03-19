# MRP Sentiment Analysis Demo

Demo video: https://youtu.be/vxoQw1DHcMI

## Project Goal

This mini project demonstrates how to use a pretrained BERT model for English sentiment analysis.
The goal is to provide a very simple and easy-to-run demo for an Artificial Intelligence MRP assignment.

## Demo

This repository includes a runnable demo script for English sentiment analysis:

```bash
python sentiment_demo.py
```

You can also watch the demo video here: https://youtu.be/vxoQw1DHcMI

## Method

- Use Hugging Face Transformers
- Load a pretrained BERT sentiment classification model
- Run sentiment analysis on several example English reviews
- Print the predicted label, confidence score, and confidence level

## How to Run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the demo:

```bash
python sentiment_demo.py
```

Note: The model will be downloaded automatically the first time you run the script.

## Example Output

```text
Sentiment Analysis Demo

Example 1
Text: I really enjoyed this movie. The story was engaging and the acting was excellent.
Label: positive
Confidence: 0.9997
Confidence level: high
------------------------------------------------------------
Example 2
Text: The product arrived late and stopped working after two days.
Label: negative
Confidence: 0.9967
Confidence level: high
------------------------------------------------------------
Example 9
Text: The movie was okay. It had some good moments, but it was a bit too long.
Label: negative
Confidence: 0.9843
Confidence level: medium
------------------------------------------------------------
```

The demo includes both clear and slightly ambiguous examples so the output is more varied.

## Files

- `README.md`: Project overview and instructions
- `requirements.txt`: Required Python packages
- `sentiment_demo.py`: Simple sentiment analysis demo script with multiple review cases
- `BERT_MRP_Sentiment_Analysis.pdf`: Project presentation document
