import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

class ResponseGenerator:
    def __init__(self):
        # The key should be loaded into os.environ inside main.py
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is missing! Did you forget to load .env?")
            
        self.llm = ChatGroq(
            temperature=0.7, 
            groq_api_key=api_key, 
            model_name="llama-3.1-8b-instant"
        )
        
        self.prompt_template = PromptTemplate(
            input_variables=["intent", "rag_context", "user_message"],
            template="""You are a highly supportive and knowledgeable college placement assistant.
The student you are talking to is currently exhibiting the following emotional or cognitive intent state: {intent}

Here is some retrieved knowledge base information related to their question or state:
---
{rag_context}
---

Student Message: "{user_message}"

Instructions:
1. Base your factual answers ONLY on the provided knowledge base information.
2. If their intent is 'COMPLAINT' (e.g. stress, rejection), be highly empathetic and use the knowledge base (like mental health or alumni advice) to comfort them.
3. If their intent is 'INFORMATION' or 'COMPARISON', give clear factual answers.
4. If you do not have the answer in the provided knowledge base, politely state that you do not have that specific information. Do not guess stats or policies.
5. Keep the response concise, conversational, and direct.

Response:"""
        )

    def generate(self, user_message: str, current_intent: str, rag_context: str) -> str:
        """Generates the response based on the intent, context, and message."""
        formatted_prompt = self.prompt_template.format(
            intent=current_intent.upper(),
            rag_context=rag_context,
            user_message=user_message
        )
        
        # Invoke LangChain model
        response = self.llm.invoke(formatted_prompt)
        return response.content
