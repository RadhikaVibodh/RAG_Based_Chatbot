
import time

from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from vector import get_retriever
import time, csv, os


model = OllamaLLM(model="llama3.2", max_tokens=300)


csv_file = "chat_log.csv"
file_exists = os.path.isfile(csv_file)

# Identify intent from user input
def classify_intent(question):
    greetings = ["hi", "hello", "hey"]
    vague_words = ["help", "support", "issue", "problem", "something wrong"]
    gratitude = ["thank you", "thanks", "thx", "appreciate", "cheers", "bye"]
    lower_q = question.lower()
    if any(word in lower_q for word in greetings):
        return "greeting"
    if any(word in lower_q for word in gratitude):
        return "gratitude"
    if len(lower_q.split()) < 4 or any(word in lower_q for word in vague_words):
        return "vague"
    return "technical"

start_time = time.time()

template = """
You are a helpful assistant and expert in centrifugal pump troubleshooting.
Reference Details: {details}
Question: {question}
Answer in a friendly, step-by-step manner. If unsure, say you’re still learning.
"""
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model
print(f"\n✅ Initialization started")
# Prepare log file
with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    if not file_exists:
        writer.writerow(["Timestamp", "Question", "Intent", "Retrieved Details", "Answer", "Response Time (s)", "Feedback"])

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
                
        elif intent == "vague":
        
            print("\nI'm still learning and will get back to you. Let me know if you have more specific details.")
            continue

        # Collect more input if not already available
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

        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            question, intent, details, result, response_time, feedback
        ])

print(f"\n✅ Initialization complete in {round(time.time() - start_time, 2)} seconds.")
