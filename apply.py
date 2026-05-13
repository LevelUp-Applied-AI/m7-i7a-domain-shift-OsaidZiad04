"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.

The model you trained in Lab 7A is an app-review sentiment classifier
(negative / neutral / positive). The news corpus is prose, not consumer
reviews — the gap between the two is the domain shift you analyze.

Reads label names from model.config.id2label — do NOT hard-code class names.
"""

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv  # python-dotenv; provided in requirements.txt
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(model_hub_id: str):
    """
    Load model and tokenizer from Hugging Face Hub.

    Returns (model, tokenizer).
    """
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    return model, tokenizer


def predict(text: str, model, tokenizer):
    """
    Predict label and probability for a single string.

    Read the label name from model.config.id2label — do not hard-code.

    Returns (predicted_label_name, predicted_probability).
    """
    # Detect the device the model is currently on
    device = next(model.parameters()).device
    
    # Tokenize text with truncation, max_length=128, return_tensors="pt"
    inputs = tokenizer(
        text, 
        truncation=True, 
        max_length=128, 
        return_tensors="pt"
    ).to(device)
    
    # Forward pass under torch.no_grad()
    with torch.no_grad():
        outputs = model(**inputs)
        
    # Softmax the logits along the last dim
    probs = torch.softmax(outputs.logits, dim=-1)
    
    # Get argmax index and the probability at that index
    pred_idx = torch.argmax(probs, dim=-1).item()
    pred_prob = probs[0, pred_idx].item()
    
    # Convert the index to a label name using model.config.id2label
    predicted_label_name = model.config.id2label[pred_idx]
    
    return predicted_label_name, float(pred_prob)


def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read corpus CSV (columns: article_id, text, category_keyword, source),
    predict for every row using the `text` column as model input,
    write predictions to output_path.

    Output columns: article_id, text_excerpt, predicted_label, predicted_probability.
    text_excerpt is the first 200 characters of the article text.
    """
    # Load model and tokenizer once
    print(f"Loading model '{model_hub_id}' from Hugging Face Hub...")
    model, tokenizer = load_classifier(model_hub_id)
    
    # Optimize inference by setting to eval mode and moving to GPU/MPS if available
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    
    # Read the CSV with pandas
    print(f"Reading corpus from '{csv_path}'...")
    df = pd.read_csv(csv_path)
    
    results = []
    
    # Iterate over rows
    print("Running predictions (this may take a minute depending on your hardware)...")
    for _, row in df.iterrows():
        text = str(row['text'])
        label, prob = predict(text, model, tokenizer)
        
        # Build the output row
        results.append({
            "article_id": row["article_id"],
            "text_excerpt": text[:200],
            "predicted_label": label,
            "predicted_probability": prob
        })
        
    # Build a DataFrame with the four output columns
    out_df = pd.DataFrame(results)
    
    # Write to output_path with index=False
    out_df.to_csv(output_path, index=False)
    print(f"Successfully processed {len(df)} articles.")


def main() -> None:
    """Read env vars; orchestrate."""
    load_dotenv()  # loads .env if present

    model_hub_id = os.environ.get("MODEL_HUB_ID")
    if not model_hub_id:
        raise SystemExit(
            "MODEL_HUB_ID is not set. Either set it in your environment or copy "
            ".env.example to .env and fill in your Hugging Face Hub model id."
        )

    corpus_path = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
    output_path = os.environ.get("OUTPUT_PATH", "predictions.csv")

    apply_to_corpus(corpus_path, model_hub_id, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()