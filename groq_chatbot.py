

import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=st.secrets["GROQ_API_KEY"]
)

prompt = ChatPromptTemplate.from_template(
    """Answer from the following context only.
Please provide the most accurate results based on the context only.

Context: {context}

Question: {input}"""
)


def generate_embedding():

    if "vectors" not in st.session_state:

        embeddings = HuggingFaceEmbeddings(
           model_name="sentence-transformers/all-MiniLM-L6-v2"
                  )

        loader = PyPDFDirectoryLoader("data")

        docs = loader.load()

        if not docs:
            st.error("No PDF documents found in the data folder.")
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        splitted = splitter.split_documents(docs)

        if not splitted:
            st.error("No text extracted from PDF documents.")
            return

        vectors = Chroma.from_documents(
         documents=splitted,
         embedding=embeddings
)

        st.session_state.embeddings = embeddings
        st.session_state.docs = docs
        st.session_state.splitted = splitted
        st.session_state.vectors = vectors

        st.success("Vector database is ready!")


st.title("GROQ LPU RAG CHATBOT")

st.write("Please click the button below to generate embeddings of your personal data.")

if st.button("Generate Embeddings"):
    generate_embedding()

user_prompt = st.text_input("Enter your query from the uploaded documents")

if st.button("Answer"):

    if user_prompt:

        if "vectors" not in st.session_state:

            st.warning("Please generate embeddings first.")

        else:

            document_context = create_stuff_documents_chain(
                model,
                prompt
            )

            retriever = st.session_state.vectors.as_retriever()

            retrieved_data = create_retrieval_chain(
                retriever,
                document_context
            )

            response = retrieved_data.invoke(
                {"input": user_prompt}
            )

            st.write("### Answer")

            st.write(response["answer"])

            with st.expander("Context from the documents"):

                if "context" in response:

                    for i, doc in enumerate(response["context"]):

                        st.write(doc.page_content)

                        st.write("-----------------------------------")

    else:

        st.warning("Please enter a query.")


        st.warning("Please enter a query.")
