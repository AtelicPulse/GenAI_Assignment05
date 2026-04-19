import os
# Upgraded PDF loader to handle complex fonts/encodings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Modern LangChain imports to avoid deprecation warnings
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma

# ==========================================
# 1. DATA LOADING AND CHUNKING (UPGRADED)
# ==========================================
def load_and_chunk_data(file_path):
    print("Loading PDF with PyMuPDF...")
    # PyMuPDF is much more resilient against weird font encodings
    loader = PyMuPDFLoader(file_path)
    documents = loader.load()
    
    # SANITY CHECK: Let's verify the text is actually readable English now
    print("\n--- SANITY CHECK: First 200 characters extracted ---")
    print(documents[0].page_content[:200].replace('\n', ' '))
    print("----------------------------------------------------\n")
    
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, 
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks from the PDF.")
    return chunks

# ==========================================
# 2. VECTOR DATABASE (CHROMA + OLLAMA)
# ==========================================
def create_vector_db(chunks, persist_directory="./chroma_db"):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    print("Creating Chroma Vector Database from scratch...")
    vectordb = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=persist_directory
    )
    return vectordb

# ==========================================
# 3. THE GENERATION BOT
# ==========================================
def ask_question(query, vectordb, top_k=3):
    # 1. Retrieve the most relevant chunks
    docs = vectordb.similarity_search(query, k=top_k)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # 2. Formulate the prompt
    prompt = f"""
    You are an expert on the Constitution of India. Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer based on the context, just say that you don't know. 
    
    Context: {context}
    
    Question: {query}
    
    Answer:
    """
    
    # 3. Generate answer using your specific local LLM
    llm = OllamaLLM(model="llama3:8b")
    response = llm.invoke(prompt)
    
    return response, docs

# ==========================================
# 4. EVALUATION FRAMEWORK (RELAXED MATCHING)
# ==========================================
def evaluate_retrieval(vectordb):
    print("\n--- Starting Evaluation (Relaxed Parameters) ---")
    
    ground_truth = {
        "What is Article 21?": ["life", "liberty", "article 21"],
        "Who appoints the Chief Justice of India?": ["president", "chief justice", "supreme court"],
        "What are the Fundamental Duties?": ["duties", "51a", "part iv"]
    }
    
    total_precision = 0
    total_recall = 0
    k = 5 
    
    for query, expected_keywords in ground_truth.items():
        print(f"\nEvaluating Query: '{query}'")
        retrieved_docs = vectordb.similarity_search(query, k=k)
        retrieved_texts = [doc.page_content.lower() for doc in retrieved_docs]
        
        relevant_retrieved = 0
        for text in retrieved_texts:
            if any(keyword in text for keyword in expected_keywords):
                relevant_retrieved += 1
                
        precision = relevant_retrieved / k
        recall = 1.0 if relevant_retrieved > 0 else 0.0
        
        total_precision += precision
        total_recall += recall
        
        print(f"Precision@{k}: {precision:.2f}")
        print(f"Recall@{k}: {recall:.2f}")

    avg_precision = total_precision / len(ground_truth)
    avg_recall = total_recall / len(ground_truth)
    
    if (avg_precision + avg_recall) == 0:
        f1_score = 0
    else:
        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall)
        
    print("\n--- Final Retrieval Metrics ---")
    print(f"Average Precision: {avg_precision:.2f}")
    print(f"Average Recall: {avg_recall:.2f}")
    print(f"Overall F1-Score: {f1_score:.2f}")

if __name__ == "__main__":
    pdf_path = "constitution.pdf"
    
    # 1. We MUST run these because the old, corrupted database was deleted
    chunks = load_and_chunk_data(pdf_path)
    vectordb = create_vector_db(chunks)
    
    # 2. Test the Bot
    question = "What are the powers of the President?"
    print(f"\nQuestion: {question}")
    answer, docs = ask_question(question, vectordb)
    print(f"\nAnswer:\n{answer}")
    
    # 3. Run Evaluation
    evaluate_retrieval(vectordb)