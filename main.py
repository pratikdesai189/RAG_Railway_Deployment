from langchain_community.document_loaders import PyPDFLoader
import os
import groq
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import faiss
from pydantic import BaseModel
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
from groq import Groq
from fastapi import FastAPI

app = FastAPI()

groq_client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
)





file_path = Path("Thesis_Pratik_Desai_1438367.pdf")
loader = PyPDFLoader(file_path)
docs = loader.load()
# print(docs[49])
all_chunks = []
for doc in docs:
    chunk=doc.page_content
    for i in range(0, len(chunk), 500):
        split_chunk = chunk[i:i+500]
        all_chunks.append(split_chunk)

# After BOTH loops end:
print(f"\nTotal chunks: {len(all_chunks)}")


response = client.embeddings.create(
    input=all_chunks,
    model="text-embedding-3-small"
)
all_embeddings = [item.embedding for item in response.data]
embeddings_array=np.array(all_embeddings).astype('float32')
# 1. What is the dimension of my vectors?
dimension = embeddings_array.shape[1]

# 2. Create the index (L2 distance)
index = faiss.IndexFlatL2(dimension) 

# 3. Verify it's ready
print(index.is_trained)

# 4. Add my vectors to the index
index.add(embeddings_array)

# 5. Verify they were added
print(index.ntotal)

class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.post("/search")
def search_and_answer(request:QueryRequest):
    query = request.question
    top_k = request.top_k
    """
    Search for relevant chunks AND generate answer with LLM

    Args:
        query: User's question
        top_k: Number of chunks to retrieve
        
    Returns:
        dict with 'answer' and 'sources'
    """
    try:

        # Step 1: Get embeddings
        response = client.embeddings.create(
            input=query,
            model="text-embedding-3-small"
        )
        query_embedding = response.data[0].embedding
        query_array = np.array([query_embedding]).astype('float32')
        
        # Step 2: Search FAISS
        distances, indices = index.search(query_array, top_k)
        
        # Step 3: Get chunks
        retrieved_chunks = []
        for idx in indices[0]:
            chunk = all_chunks[idx]
            retrieved_chunks.append(chunk)
        
        # Step 4: Create prompt
        context = "\n\n".join(retrieved_chunks)
        prompt = f"""Based on the following context, answer the question.

        Context:
        {context}

        Question: {query}

        Answer based only on the context above:"""
            


            
        groq_response = groq_client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile",
    )  # Your Groq API call here
        answer = groq_response.choices[0].message.content  # Extract answer from groq_response
            
            # Step 6: Return answer + sources
        return {
            "answer": answer,
            "sources": retrieved_chunks
        }

        result = search_and_answer("What is the LBPH recogniser?", top_k=3)

        print("ANSWER:")
        print(result["answer"])
        print("\nSOURCES:")
        for i, source in enumerate(result["sources"], 1):
            print(f"\nSource {i}:")
            print(source[:200])
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    
    # Step 1: Get port from environment
    port = os.getenv("PORT", "8000")
    
    # Step 2: YOUR TASK - Convert port to integer
    # Hint: What function converts strings to integers?
    
    # Step 3: Start the server
    uvicorn.run("main:app", host="0.0.0.0", port=int(port))