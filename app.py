import streamlit as st
import os
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

st.set_page_config(page_title="MilNER + RAG", layout="wide") 
st.title("Military Intelligence Document Analyser") 

@st.cache_resource 
def load_models(): 
    # Use the same checkpoint logic as combined_pipeline.py
    model_dir = "./mil-ner-model"
    if not os.path.exists(model_dir):
        return None, None
        
    checkpoints = [os.path.join(model_dir, d) for d in os.listdir(model_dir) if d.startswith("checkpoint")]
    if not checkpoints:
        return None, None
    latest_checkpoint = max(checkpoints, key=os.path.getmtime)
    
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForTokenClassification.from_pretrained(latest_checkpoint)
    ner = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=-1) 
    
    embed = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2") 
    vs = Chroma(persist_directory="./chroma_db", embedding_function=embed) 
    
    return ner, vs

ner_model, vectorstore = load_models() 

if not ner_model:
    st.error("NER model not found. Please ensure the model is trained and located in ./mil-ner-model.")
    st.stop()

col1, col2 = st.columns(2) 

with col1:
    st.subheader("Entity Extraction") 
    text_input = st.text_area("Paste a document or paragraph:", height=200) 
    
    if text_input: 
        entities = ner_model(text_input)
        st.write("**Extracted entities:**") 
        for ent in entities: 
            color = {"MIL-UNIT": "blue", "WEAPON": "red", "LOCATION": "green", "PERSON": "orange"}.get(ent["entity_group"], "gray") 
            st.markdown(f":{color}[**{ent['word']}**] — {ent['entity_group']} " f"(confidence: {ent['score']:.2f})") 

with col2: 
    st.subheader("Ask a Question") 
    query = st.text_input("Ask anything about the document corpus:") 
    
    if query: 
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if not groq_api_key:
            st.warning("To generate an AI answer, please set the `GROQ_API_KEY` environment variable.")
            st.info("Retrieved context:")
            docs = vectorstore.similarity_search(query, k=5)
            for i, doc in enumerate(docs):
                st.write(f"**Doc {i+1}**")
                st.write(doc.page_content[:400] + "...")
        else:
            with st.spinner("Retrieving and generating answer..."): 
                try:
                    from langchain_groq import ChatGroq
                    from langchain.chains import RetrievalQA
                    from langchain.prompts import PromptTemplate
                    
                    llm = ChatGroq(model_name="llama3-8b-8192", temperature=0.1, api_key=groq_api_key)
                    prompt_template = """You are a military intelligence analyst assistant. Use ONLY the following retrieved context to answer the question. If you cannot find the answer in the context, say "Insufficient data in corpus." Context: {context} Question: {question} Answer (cite the source document where possible): """
                    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"]) 
                    
                    rag_chain = RetrievalQA.from_chain_type(
                        llm=llm, 
                        chain_type="stuff", 
                        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}), 
                        chain_type_kwargs={"prompt": PROMPT}, 
                        return_source_documents=True 
                    ) 
                    
                    result = rag_chain.invoke({"query": query})
                    
                    st.write("**Answer:**") 
                    st.write(result["result"]) 
                    st.write("**Source chunks used:**")
                    for doc in result["source_documents"]: 
                        with st.expander(doc.metadata.get("source", "unknown source")): 
                            st.write(doc.page_content[:400] + "...")
                except ImportError:
                    st.error("Please install langchain-groq (pip install langchain-groq)")
