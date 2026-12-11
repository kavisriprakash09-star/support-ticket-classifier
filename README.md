# Support-Ticket Category & Urgency Classifier

An NLP-based support ticket classifier that predicts the ticket category (Billing inquiry, Cancellation request, Product inquiry, Refund request, or Technical issue) and assigns an urgency level (High, Medium, Low) using Streamlit.

## Metrics
- Accuracy: 0.2054
- Weighted F1-score: 0.2054

## How to Run
1. python -m venv .venv
2. .venv\Scripts\Activate.ps1
3. pip install pandas scikit-learn streamlit joblib
4. python train.py
5. streamlit run app.py
