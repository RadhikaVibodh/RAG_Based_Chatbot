#from langchain import OllamaLLM
from langchain_ollama import OllamaLLM
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2")
template = """You are a helpful assistant. Answer the question as if you are a centrifugal pump service expert.
you are given a centrifugal pump with the following specifications:
Here are some relevant details about the pump: {details}
Here is the question: {question}
Answer the question based on the information provided above.
"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

while True:
    print ("n\n-------------------------------------------------------")
    question = input(" Ask your question (q to quit): ")
    print ("n\n")
    if question.lower() == 'q':
        break
#   question = input("Enter your question: ")
#   if question.lower() == 'exit':
#       break

    details = retriever.invoke(question)

    result = chain.invoke({"details": details, "question": question})
    print(result)

