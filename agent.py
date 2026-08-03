import logging
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from openai import OpenAI
import os
from dotenv import load_dotenv

# 1. הגדרת יומן פעולות (Logging)
# הקוד הזה ייצור קובץ בשם 'agent_logs.log' באותה תיקייה
logging.basicConfig(
    filename='agent_logs.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# הגדרות המודל וה-API
load_dotenv() # טוען את המפתח מהקובץ env.
api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)
model_path = "./model_files"

# טעינת המודל (ה"מוח")
model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

# 1. פונקציית סיווג
def classify_inquiry(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    outputs = model(**inputs)
    category = model.config.id2label[outputs.logits.argmax(-1).item()]
    # כאן אנחנו מתעדים את הפעולה
    logging.info(f"Classification successful: Input='{text}' | Detected Category='{category}'")
    return model.config.id2label[outputs.logits.argmax(-1).item()]



# 2. פונקציית שליפת מדיניות
def lookup_policy(category):
    policies = {
        "Credit Reporting": "For issues with credit reports: Please check your credit score via the annual free report website or file a dispute if you find inaccuracies.",
        "Debt Collection": "For debt collection issues: Verify the debt validity, review your rights under the FDCPA, and communicate with us in writing.",
        "Bank Account/Service": "For bank account or savings issues: Please log in to your online banking portal to review transactions or visit your local branch for assistance.",
        "Credit Card": "For credit card issues: Please block your card via the app if stolen or contact our security team at *9999 for unauthorized charges.",
        "Mortgage": "For mortgage issues: Please schedule an appointment with a dedicated mortgage advisor at your branch to discuss your options.",
        "Money Transfer/Crypto": "For money transfer or crypto issues: Please provide the transaction ID and ensure your digital wallet credentials are secure.",
        "Loans": "For loan or lease issues: Please review your repayment schedule in your account dashboard or contact the loan servicing department.",
        "General Financial Service": "For general inquiries: We are here to help! Please reach out to our main customer support line at *1000 for further guidance."
    }
    policy = policies.get(category, "For general assistance, please contact our main customer support line at *1000.")
    # כאן אנחנו מתעדים את שליפת המדיניות
    logging.info(f"Policy Lookup successful: Category='{category}' | Policy='{policy}'")
    return policy
    
# 3. פונקציית ניסוח התשובה (LLM)
def generate_response(message, policy):
    logging.info("Calling LLM to draft response...")
    prompt = f"Customer said: '{message}'. Policy: '{policy}'. Write a polite bank response."
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )
    answer = response.choices[0].message.content
    logging.info("LLM response generated successfully.")
    return answer


# 4. הפעלה ראשית
def run_agent(message):
    logging.info("--- Starting new agent workflow ---")
    category = classify_inquiry(message)
    policy = lookup_policy(category)
    final_response = generate_response(message, policy)
    logging.info("--- Workflow completed successfully ---")
    return final_response

# הרצה
if __name__ == "__main__":
    result = run_agent("I need to discuss the interest rates for my home mortgage renewal.")
    print(f"\nFinal Agent Response:\n{result}")