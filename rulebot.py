import streamlit as st

from langchain_huggingface import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


DB_FAISS_PATH = "vectorestore/db_faiss"
@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name= 'sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt= PromptTemplate(template=custom_prompt_template, input_variables=["context","question"])
    return prompt


def load_llm(huggingface_repo_id):
    tokenizer = AutoTokenizer.from_pretrained(huggingface_repo_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(huggingface_repo_id)
    
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.5
    )   
    llm = HuggingFacePipeline(pipeline=pipe)
    return llm


def main():
    st.title("RuleBot!")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("ask question...")

    if prompt:
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        
        custom_prompt_template = """
        Use the pieces of information provided in the context to answer user's question.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Don't provide anything out of the given context.

        Context:{context}
        Question: {question}

        Start the answer directly. No small talk please.
        """

        huggingface_repo_id = "google/flan-t5-base"
        llm=load_llm(huggingface_repo_id) 

        try:
            vectorstore = get_vectorstore()
            if vectorstore is None:
                st.error("Vector store could not be loaded.")
                
            qa_chain = RetrievalQA.from_chain_type(
                llm=load_llm(huggingface_repo_id=huggingface_repo_id),
                chain_type="stuff",
                retriever= vectorstore.as_retriever(search_kwargs={"k":3}),
                return_source_documents=True,
                chain_type_kwargs={'prompt': set_custom_prompt(custom_prompt_template)}
            )
            response=qa_chain.invoke({"query": prompt})
            result = response["result"]
            source_documents = response["source_documents"]

            result_to_show = result + "\n Source Docs: \n" + str(source_documents)
            #response = "Hi.I am rulebot" 
            st.chat_message("assistant").markdown(result_to_show)
            st.session_state.messages.append({'role': 'assistant', 'content': result_to_show})

        except Exception as e:
            st.error(f"An error occurred: {e}")

if __name__ == "__main__":
    main() 