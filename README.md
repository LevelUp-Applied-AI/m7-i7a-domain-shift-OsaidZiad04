```markdown
# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus

```

## TODO for learner — fill these in before submitting

* **Hugging Face Hub model URL:** `https://huggingface.co/Oss04/m7-app-review-sentiment`
* **Reproducibility command:** `$env:MODEL_HUB_ID="Oss04/m7-app-review-sentiment"; python apply.py`
* **What the model was trained on and why we're applying it here:**
This project utilizes a fine-tuned DistilBERT model, originally trained on the AARSynth dataset consisting of subjective, first-person app reviews. The original objective of the model was to classify consumer sentiment into positive, neutral, or negative categories based on their direct experiences, complaints, or praises regarding software applications. App reviews typically contain highly emotional language and specific terminology related to software functionality, such as 'crashes', 'bugs', 'money', and 'subscriptions'.
In this Integration Task, we apply this fine-tuned app-review sentiment classifier to a completely different domain: a corpus of 1,033 objective, third-person tech and entertainment news articles. The goal of this cross-domain application is to study the phenomenon of 'Domain Shift'. By forcing the model to evaluate journalistic prose using the semantic boundaries it learned from user complaints, we expect to uncover critical vulnerabilities in how the model interprets context. Specifically, we anticipate that the model will struggle to differentiate between objective reporting of negative events (like a company bankruptcy or a tragic accident) and actual negative author sentiment. Furthermore, we expect the model to misinterpret software-related vocabulary—such as 'cut off' or 'disappearing'—when used metaphorically in news articles, incorrectly flagging neutral or positive factual reporting as negative consumer sentiment. Analyzing these failure modes provides essential engineering insights into why models must be properly calibrated and domain-adapted before being deployed into production pipelines outside their original training distribution.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](https://www.google.com/search?q=LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.

```

```