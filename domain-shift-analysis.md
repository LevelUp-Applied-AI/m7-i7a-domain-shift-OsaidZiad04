# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The model exhibits a strong skew toward the negative class, reflecting its training on app reviews where user complaints dominate.

| Label | Count |
|---|---|
| positive | 118 |
| neutral | 422 |
| negative | 493 |

## Confidence distribution

- **Mean predicted probability:** 0.6283
- **Median predicted probability:** 0.5871
- **Proportion with probability > 0.9:** 6.87%
- **Proportion with probability < 0.6:** 52.86%

The confidence distribution highlights a severe drop in model certainty due to the domain shift. With a median probability of just 0.5871 and over half the corpus (52.86%) predicted with low confidence (< 0.6), the model is visibly struggling to map journalistic prose to its app-review decision boundaries. It is rarely highly confident (only 6.87% > 0.9), confirming that the semantic gap between domains creates massive uncertainty.

## Five qualitative examples

### Example 1
- **Article id & excerpt:** `NEWS_0028` — "(CNN) -- The days of being cut off from the Internet while you're on a plane are quickly disappearing. An American Airlines passenger uses Wi-Fi..."
- **Predicted label and probability:** Negative (0.5686)
- **Interpretation:** Clearly wrong (Semantic Shift). In app reviews, phrases like "cut off" and "disappearing" indicate bugs, crashes, and severe frustration. In this news prose, it describes the *elimination* of a problem (introducing in-flight Wi-Fi). The model fails to understand the negation of a negative state.

### Example 2
- **Article id & excerpt:** `NEWS_0013` — "(CNN) -- No budget for a new computer in this recession? It's a common malady these days..."
- **Predicted label and probability:** Negative (0.6252)
- **Interpretation:** Suspicious (Financial Friction Transfer). The model maps "No budget" to negative sentiment. In app reviews, financial terms usually indicate consumer anger over pricing or subscriptions. Here, it is merely a conversational journalistic hook, not a direct complaint.

### Example 3
- **Article id & excerpt:** `NEWS_0002` — "LOS ANGELES, California (CNN) -- Oscar-nominated director John Singleton accidentally struck and killed a pedestrian..."
- **Predicted label and probability:** Negative (0.8150)
- **Interpretation:** Suspicious (Conflating Subject Matter with Sentiment). The event is tragic, but the journalistic tone is objective. The model reacts strongly to "killed" (a hyper-negative term in app reviews, e.g., "killed my battery"). It fails to separate objective news reporting from subjective user sentiment.

### Example 4
- **Article id & excerpt:** `NEWS_0022` — "LONDON, England (CNN) -- Baz Luhrmann is the type of director for whom the word innovative was invented..."
- **Predicted label and probability:** Positive (0.8378)
- **Interpretation:** Reasonable (Direct Lexical Transfer). The model succeeds here with high confidence. The word "innovative" operates identically in both domains. An "innovative app" and an "innovative director" both carry unambiguous positive sentiment that survives the domain shift.

### Example 5
- **Article id & excerpt:** `NEWS_0016` — "(Mashable) -- Stuart Hughes... is at it again, this time with a diamond-clad iPhone 4 with a price tag of 5 million pounds..."
- **Predicted label and probability:** Neutral (0.5638)
- **Interpretation:** Reasonable (Objective Neutrality). The model correctly classifies this as neutral. The text focuses on descriptive features ("diamond-clad") without strong emotional adjectives, mapping well to neutral app reviews that simply state facts about software updates.

## Engineering judgment

I would **not** ship this model to production for news domain sentiment classification in its current state. The domain shift from subjective, first-person evaluations (app reviews) to objective, third-person prose (journalism) causes critical semantic misinterpretations, particularly with "software failure" vocabulary (e.g., *crash, disappearing*) being used metaphorically in news. Furthermore, the model's confidence distribution is poorly calibrated for this domain, leading to high-confidence false positives when it encounters objective reporting of tragic events. To safely deploy, we would need to implement strict confidence thresholding (e.g., abstaining from predictions where probability < 0.85) and perform Domain-Adaptive Pre-Training (DAPT) followed by a few-shot fine-tuning pass on labeled news data to correct its lexical biases.