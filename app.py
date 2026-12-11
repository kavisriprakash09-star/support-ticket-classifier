import joblib
import streamlit as st

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎫")

model = joblib.load("ticket_classifier.joblib")

HIGH_KEYWORDS = ["urgent", "immediately", "asap", "critical", "emergency", "data loss", "cannot access", "account hacked"]
MEDIUM_KEYWORDS = ["not working", "issue", "problem", "error", "failed", "refund", "billing", "charged", "delay", "slow"]


def predict_urgency(text: str) -> str:
    lowered = text.lower()
    if any(word in lowered for word in HIGH_KEYWORDS):
        return "High"
    if any(word in lowered for word in MEDIUM_KEYWORDS):
        return "Medium"
    return "Low"


st.title("🎫 Support Ticket Category & Urgency Classifier")
st.write("Paste a customer support ticket below to predict its category and urgency level.")

sample_ticket = st.selectbox(
    "Or pick a sample ticket:",
    [
        "",
        "My account is locked and I need access immediately for an urgent meeting!",
        "The app is not working properly after the update and throwing an error.",
        "I was charged twice on my bill and would like a refund.",
        "Can you share more details about your annual plan features?",
    ],
)

ticket_text = st.text_area("Support Ticket Text", value=sample_ticket, height=140, placeholder="Type or paste ticket here...")

if st.button("Classify Ticket"):
    cleaned = ticket_text.strip()
    if not cleaned:
        st.warning("Please enter or select a support ticket first.")
    else:
        category = model.predict([cleaned])[0]
        urgency = predict_urgency(cleaned)

        st.subheader("Prediction Result")
        st.write(f"**Predicted Category:** {category}")
        st.write(f"**Urgency Level:** {urgency}")
