# Customer Sentiment with DistilBERT

A small app that reads a customer's message and sorts it as **Satisfied**, **Neutral** or **Disappointed**, with the model's confidence.

I fine-tuned [`distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) in Google Colab and built the app with Streamlit.

## Data

The model was trained on the `sentiment` part of [`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval), a set of labelled tweets. I used its own train, validation and test splits.

The dataset's labels are negative, neutral and positive. This project shows them as Disappointed, Neutral and Satisfied.

## Results

Measured on the 12,284 tweets in the test split, which was not used for training:

| Metric | Score |
|---|---|
| Accuracy | 0.6983 |
| Macro-F1 | 0.6958 |

Confusion matrix (rows are the true label, columns are the model's guess):

| | Disappointed | Neutral | Satisfied |
|---|---|---|---|
| **Disappointed** | 2878 | 963 | 131 |
| **Neutral** | 1148 | 4025 | 764 |
| **Satisfied** | 73 | 627 | 1675 |

Most mistakes involve Neutral. The model mixed up Satisfied and Disappointed in only 204 of 12,284 tweets (1.7%).

## Limitations

- The model learned from tweets, not customer messages. Its accuracy on real customer messages has not been measured.
- On the test tweets, about 3 in 10 predictions were wrong.
- Confidence shows how strongly the model prefers its answer. It can be confident and wrong.

## How to run

The trained model is too large for GitHub, so you need to create it first.

**1. Train the model**

1. Open `customer_sentiment.ipynb` in Google Colab.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run all the cells. `model.zip` downloads after training, and the test results appear at the end.
4. Extract the zip so that the `model` folder sits next to `app.py`.

**2. Start the app (Windows)**

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

On macOS or Linux, use `python3` in the first command and `.venv/bin/python` in the other two.

## Files

| File | Purpose |
|---|---|
| `customer_sentiment.ipynb` | Trains and evaluates the model |
| `app.py` | The Streamlit app |
| `requirements.txt` | Packages the app needs |
