import gradio as gr
import pickle
import numpy as np

# Load trained model
with open("loan_eligibility_model.pkl", "rb") as f:
    model = pickle.load(f)

def predict_loan(applicant_income, coapplicant_income, credit_history):
    X = np.array([[applicant_income, coapplicant_income, credit_history]])
    prediction = model.predict(X)[0]

    if prediction == 1:
        return "✅ Eligible for Loan", "Good income level and positive credit history"
    else:
        return "❌ Not Eligible for Loan", "Low income or poor credit history"

interface = gr.Interface(
    fn=predict_loan,
    inputs=[
        gr.Number(label="Applicant Income"),
        gr.Number(label="Co-applicant Income"),
        gr.Radio([0,1], label="Credit History (1 = Good, 0 = Bad)")
    ],
    outputs=[
        gr.Textbox(label="Decision"),
        gr.Textbox(label="Reason")
    ],
    title="Loan Eligibility Prediction System",
    description="Machine Learning based loan approval decision support tool"
)

if __name__ == "__main__":
    interface.launch()
