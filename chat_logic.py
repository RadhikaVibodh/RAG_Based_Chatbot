import time
import csv
import os
from flask import session
from langchain_ollama import OllamaLLM
from langchain.prompts import ChatPromptTemplate
from vector import get_retriever

# Initialize model
#model = OllamaLLM(model="llama3")
model = OllamaLLM(model="mistral", max_tokens=300) 
# Define prompt template
template = """
You are a helpful assistant and expert in centrifugal pump troubleshooting.
Reference Details: {details}
Question: {question}
Answer in a friendly, step-by-step manner. If unsure, say you’re still learning.
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

# Session setup
csv_file = "chat_log.csv"
file_exists = os.path.isfile(csv_file)

# Create chat log CSV file if not exists
if not file_exists:
    with open(csv_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Question", "Intent", "Retrieved Details", "Answer", "Response Time (s)", "Feedback"])

# Intent classification
def classify_intent(question):
    greetings = ["hi", "hello", "hey"]
    gratitude = ["thank you", "thanks", "thx", "appreciate", "cheers", "bye"]
    lower_q = question.lower()

    if any(word in lower_q for word in greetings):
        return "greeting"
    if any(word in lower_q for word in gratitude):
        return "gratitude"

    tech_keywords = ["pump", "vibration", "leak", "stopped", "noise", "overheat", "packing", "seal", "motor", "fluid", "flow", "rpm", "pressure", "temperature"]
    
    if len(lower_q.split()) < 4 and not any(k in lower_q for k in tech_keywords):
        return "vague"

    return "technical"


# CLI interface
if __name__ == '__main__':
    print("\n✅ Initialization started")
    session_memory = {}

    while True:
        print("\n-------------------------------------------------------")
        question = input(" Ask your question (q to quit): ").strip()
        if question.lower() == 'q':
            break

        intent = classify_intent(question)

        if intent == "greeting":
            print("\nHi there! How can I assist you with your pump issues today?")
            continue
        elif intent == "gratitude":
            print("\nYou're welcome! Would you like to end the session? (y/n): ", end="")
            if input().strip().lower() == 'y':
                print("Goodbye! 👋")
                break
            continue
        elif intent == "vague":
            print("\nI'm still learning and will get back to you. Let me know if you have more specific details.")
            continue

        if "pump_type" not in session_memory:
            session_memory["pump_type"] = input("Can you tell me the type of pump you're referring to? ").strip()
        if "symptoms" not in session_memory:
            session_memory["symptoms"] = input("What issue are you noticing? (e.g., vibration, overheating, leakage): ").strip()
        if "recent_activity" not in session_memory:
            session_memory["recent_activity"] = input("Any recent maintenance or operational changes? ").strip()

        retriever = get_retriever()
        details = retriever.invoke(question)

        start_time = time.time()
        result = chain.invoke({"details": details, "question": question})
        response_time = round(time.time() - start_time, 2)

        print("\nResponse:\n", result)
        print(f"\nResponse Time: {response_time} seconds")

        feedback = input("Your feedback (press Enter to skip, type 'n' to rephrase): ").strip()
        if feedback.lower() == 'n':
            print("Okay, let's try to rephrase that based on your input.")
            session_memory.clear()
            continue

        with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                question, intent, details, result, response_time, feedback
            ])

    print(f"\n✅ Session ended in {round(time.time() - start_time, 2)} seconds.")

# Web interface logic
def get_bot_response(user_input):
    if "session_memory" not in session:
        session["session_memory"] = {}

    memory = session["session_memory"]

    # Classify user's intent
    intent = classify_intent(user_input)

    # 🟢 Handle greetings and gratitude quickly
    if intent == "greeting":
        return "👋 Hi there! How can I assist you with your pump issues today?"
    elif intent == "gratitude":
        return "🙏 You're welcome! Let me know if you need more help."
    elif intent == "vague":
        return "🤖 I'm still learning. Please share more specific symptoms like 'vibration', 'noise', etc."

    # 🟠 If memory is not yet filled, continue collecting it
    if "pump_type" not in memory:
        memory["pump_type"] = user_input
        session["session_memory"] = memory
        return "🔧 What issue are you noticing? (e.g., vibration, overheating, leakage)"
    
    if "symptoms" not in memory:
        memory["symptoms"] = user_input
        session["session_memory"] = memory
        return "🧰 Any recent maintenance or operational changes?"

    if "recent_activity" not in memory:
        memory["recent_activity"] = user_input
        session["session_memory"] = memory
        return "✅ Thanks! Now tell me your question about the issue you're facing."

    # 🔵 Only now invoke RAG chain — once memory and intent both are complete
    retriever = get_retriever()
    details = retriever.invoke(user_input)

    response_start = time.time()
    result = chain.invoke({"details": details, "question": user_input})
    response_time = round(time.time() - response_start, 2)

    return f"{result}\n\n🕒 Responded in {response_time} sec"