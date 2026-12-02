# Domain AI Assistant

## Purpose

A company wants an AI assistant that can generate useful answers to user questions in a specific domain, such as education, computer support or general information. This project builds a small decoder-only transformer (DistilGPT-2) fine-tuned on instruction-response data, and serves it through a Streamlit web app.

## Project links

- Model on Hugging Face: https://huggingface.co/gulparamoosa/domain-assistant
- Live app: https://YOUR-APP.streamlit.app
- Base model: distilgpt2
- Dataset: databricks/databricks-dolly-15k (2,000 short question-answer rows)

## Files in this repository

| File | Purpose |
|---|---|
| app.py | Streamlit app. It loads the model from the Hugging Face Hub and generates answers. |
| requirements.txt | Python packages needed to run the app. |
| train_model.py | Training script used to fine-tune the model (dataset, tokenization, training, saving). |
| .gitignore | Files that Git should not upload. |
| README.md | This file. |

## How to run the app

1. Install Python 3.10 or newer.
2. Download or clone this repository:

        git clone https://github.com/gulparamoosa/domain-ai-assistant.git
        cd domain-ai-assistant

3. Install the packages:

        pip install -r requirements.txt

4. Start the app:

        python -m streamlit run app.py

5. Open the link shown in the terminal (usually http://localhost:8501).

The first run downloads the model (about 350 MB) from the Hugging Face Hub, so it can take a minute.

## How to use the app

1. Type a question or pick an example.
2. Adjust Temperature (higher = more random), Top-p and Max new tokens if you want.
3. Click Generate answer.

## How to retrain the model

Open Google Colab, select a GPU runtime, install the packages and run train_model.py:

    pip install transformers datasets accelerate
    python train_model.py

## Results

| Metric | Value |
|---|---|
| Validation loss | YOUR_LOSS |
| Validation perplexity | YOUR_PPL |

## Limitations

The model is small and was trained on little data, so answers can be wrong, repetitive or off-topic. Do not use it for medical, legal or safety-critical advice.# domain-ai-assistant
