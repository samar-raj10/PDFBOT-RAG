import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd

import base64
import hashlib
import io
import json
import math
import os
import tempfile
import unicodedata
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, TypedDict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain.prompts import PromptTemplate
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def _import_retriever_class(class_name: str, module_names: tuple[str, ...]) -> Any:
    import_errors = []
    for module_name in module_names:
        try:
            module = import_module(module_name)
        except ImportError as error:
            import_errors.append(error)
            continue
        retriever_class = getattr(module, class_name, None)
        if retriever_class is not None:
            return retriever_class
    error = ImportError(
        f"Could not import {class_name} from any supported LangChain module: "
        + ", ".join(module_names)
    )
    if import_errors:
        raise error from import_errors[-1]
    raise error


BM25Retriever = _import_retriever_class(
    "BM25Retriever",
    ("langchain_community.retrievers", "langchain_classic.retrievers"),
)
EnsembleRetriever = _import_retriever_class(
    "EnsembleRetriever",
    ("langchain.retrievers", "langchain_classic.retrievers"),
)

BM25_WEIGHT = 0.5
DENSE_WEIGHT = 0.5
RETRIEVAL_K = 4
BM25_TOKENIZER_VERSION = 2
BM25_CACHE_PATH = Path("bm25_documents.json")
RAG_MANIFEST_PATH = Path("rag_index_manifest.json")
FAISS_INDEX_PATH = Path("faiss.index")
STOP_WORDS = frozenset(
    ENGLISH_STOP_WORDS.difference({"no", "not", "nor", "without"})
)


class PdfPayload(TypedDict):
    name: str
    content: bytes
    sha256: str


# get text from pdf
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text


# to get chunks from text
def get_text_chunks(text, model_name):
    if model_name == "Google AI":
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100
        )
    chunks = text_splitter.split_text(text)
    return chunks


# embeddings and storage
def embed_store(text_chunks, model_name, api_key=None):
    if model_name == "Google AI":
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", google_api_key=api_key
        )
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(str(FAISS_INDEX_PATH))
    return vector_store


# conversational chain
def get_conversation(model_name, vectorstore=None, api_key=None):
    if model_name == "Google AI":
        prompt_template = """ 

          Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
          provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
          Context:\n {context}?\n
          Question: \n{question}?\n


          Answer: 
          """
        model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0.3,google_api_key=api_key)
        prompt = PromptTemplate(template=prompt_template,input_variables=["context","question"])
        chain = create_stuff_documents_chain(model, prompt)
        return chain


def preprocess_text(text: str) -> list[str]:
    cleaned = "".join(
        " " if unicodedata.category(character).startswith("P") else character
        for character in text.casefold()
    )
    return [word for word in cleaned.split() if word not in STOP_WORDS]


def create_bm25_retriever(
    documents: list[Document],
    k: int = RETRIEVAL_K,
) -> BaseRetriever:
    if not documents:
        raise ValueError("Cannot create a BM25 retriever without documents.")
    return BM25Retriever.from_documents(
        documents,
        preprocess_func=preprocess_text,
        k=k,
    )


def build_hybrid_retriever(
    vector_retriever: BaseRetriever,
    bm25_retriever: BaseRetriever | None,
    bm25_weight: float = BM25_WEIGHT,
    dense_weight: float = DENSE_WEIGHT,
) -> BaseRetriever:
    if bm25_retriever is None:
        return vector_retriever
    if (
        not math.isfinite(bm25_weight)
        or not math.isfinite(dense_weight)
        or bm25_weight < 0
        or dense_weight < 0
    ):
        raise ValueError("Retriever weights must be finite and non-negative.")
    weight_total = bm25_weight + dense_weight
    if not math.isfinite(weight_total) or weight_total <= 0:
        raise ValueError("Retriever weights must have a finite, positive sum.")
    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[dense_weight / weight_total, bm25_weight / weight_total],
    )


def retrieve_context_documents(
    retriever: BaseRetriever,
    query: str,
    limit: int = RETRIEVAL_K,
) -> list[Document]:
    return retriever.invoke(query)[:limit]


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        json.dump(payload, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def save_bm25_retriever(
    retriever: BaseRetriever,
    path: Path | None = None,
) -> None:
    """Persist the BM25 documents as JSON so the retriever can be safely rebuilt."""
    path = path or BM25_CACHE_PATH
    documents = getattr(retriever, "docs", None)
    if not documents:
        raise ValueError("The BM25 retriever has no documents to persist.")
    _write_json_atomically(
        path,
        {
            "schema_version": 1,
            "documents": [
                {"page_content": document.page_content, "metadata": document.metadata}
                for document in documents
            ],
        },
    )


def load_bm25_retriever(path: Path | None = None) -> BaseRetriever | None:
    """Rebuild BM25 from its JSON document cache; return None if the cache is absent."""
    path = path or BM25_CACHE_PATH
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError(f"Unsupported BM25 cache format: {path}")
    cached_documents = payload.get("documents")
    if not isinstance(cached_documents, list) or not cached_documents:
        raise ValueError(f"BM25 cache contains no documents: {path}")

    documents = []
    for cached_document in cached_documents:
        if (
            not isinstance(cached_document, dict)
            or not isinstance(cached_document.get("page_content"), str)
            or not isinstance(cached_document.get("metadata", {}), dict)
        ):
            raise ValueError(f"Invalid document entry in BM25 cache: {path}")
        documents.append(
            Document(
                page_content=cached_document["page_content"],
                metadata=cached_document.get("metadata", {}),
            )
        )
    return create_bm25_retriever(documents)


def _uploaded_pdf_payloads(pdf_docs) -> list[PdfPayload]:
    payloads: list[PdfPayload] = []
    for index, pdf in enumerate(pdf_docs):
        if hasattr(pdf, "getvalue"):
            content = pdf.getvalue()
        else:
            position = pdf.tell()
            content = pdf.read()
            pdf.seek(position)
        if not isinstance(content, bytes):
            raise TypeError("PDF upload content must be bytes.")
        payloads.append({
            "name": str(getattr(pdf, "name", f"document-{index + 1}.pdf")),
            "content": content,
            "sha256": hashlib.sha256(content).hexdigest(),
        })
    return payloads


def _source_fingerprint(pdf_payloads: list[PdfPayload]) -> str:
    sources = [
        {"name": payload["name"], "sha256": payload["sha256"]}
        for payload in pdf_payloads
    ]
    return hashlib.sha256(
        json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _load_index_manifest() -> dict[str, Any] | None:
    if not RAG_MANIFEST_PATH.is_file():
        return None
    manifest = json.loads(RAG_MANIFEST_PATH.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("source_fingerprint"), str)
    ):
        raise ValueError(f"Invalid RAG index manifest: {RAG_MANIFEST_PATH}")
    return manifest


def _process_pdf_payloads(
    pdf_payloads: list[PdfPayload],
    model_name: str,
    api_key: str,
) -> tuple[int, BaseRetriever, str]:
    if not pdf_payloads:
        raise ValueError("Upload at least one PDF before processing.")
    source_fingerprint = _source_fingerprint(pdf_payloads)

    pdf_streams = [io.BytesIO(payload["content"]) for payload in pdf_payloads]
    corpus_text = get_pdf_text(pdf_streams)
    if not corpus_text.strip():
        raise ValueError("No extractable text found in the supplied PDFs.")
    text_chunks = get_text_chunks(corpus_text, model_name)
    if not text_chunks:
        raise ValueError("The PDFs did not produce any text chunks.")

    if RAG_MANIFEST_PATH.exists():
        RAG_MANIFEST_PATH.unlink()
    embed_store(text_chunks, model_name, api_key)
    documents = [
        Document(page_content=chunk, metadata={"chunk_id": chunk_id})
        for chunk_id, chunk in enumerate(text_chunks)
    ]
    bm25_retriever = create_bm25_retriever(documents)
    save_bm25_retriever(bm25_retriever)
    _write_json_atomically(
        RAG_MANIFEST_PATH,
        {
            "schema_version": 1,
            "source_fingerprint": source_fingerprint,
            "source_files": [
                {"name": payload["name"], "sha256": payload["sha256"]}
                for payload in pdf_payloads
            ],
        },
    )
    return len(text_chunks), bm25_retriever, source_fingerprint


def process_pdf_documents(
    pdf_docs,
    model_name: str,
    api_key: str,
) -> tuple[int, BaseRetriever, str]:
    return _process_pdf_payloads(
        _uploaded_pdf_payloads(pdf_docs),
        model_name,
        api_key,
    )


def load_vector_store(api_key: str) -> FAISS | None:
    if _load_index_manifest() is None:
        return None
    if not all(
        (FAISS_INDEX_PATH / filename).is_file()
        for filename in ("index.faiss", "index.pkl")
    ):
        return None
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key,
    )
    return FAISS.load_local(
        str(FAISS_INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _remember_bm25_retriever(
    source_fingerprint: str,
    retriever: BaseRetriever | None,
) -> None:
    st.session_state["_bm25_source_fingerprint"] = source_fingerprint
    st.session_state["_bm25_tokenizer_version"] = BM25_TOKENIZER_VERSION
    st.session_state["_bm25_retriever"] = retriever


def _session_bm25_retriever(source_fingerprint: str) -> BaseRetriever | None:
    if not BM25_CACHE_PATH.is_file():
        _remember_bm25_retriever(source_fingerprint, None)
        return None
    if (
        st.session_state.get("_bm25_source_fingerprint") == source_fingerprint
        and st.session_state.get("_bm25_tokenizer_version")
        == BM25_TOKENIZER_VERSION
    ):
        cached_retriever = st.session_state.get("_bm25_retriever")
        if cached_retriever is not None:
            return cached_retriever
    bm25_retriever = load_bm25_retriever()
    _remember_bm25_retriever(source_fingerprint, bm25_retriever)
    return bm25_retriever


#get user input

def user_input(
    user_question,
    model_name,
    api_key,
    pdf_docs,
    conversation_history,
    bm25_weight: float = BM25_WEIGHT,
    dense_weight: float = DENSE_WEIGHT,
):
    if not api_key:
        st.warning("Please enter your Google API key.")
        return

    pdf_payloads = _uploaded_pdf_payloads(pdf_docs) if pdf_docs else []
    source_fingerprint = _source_fingerprint(pdf_payloads) if pdf_payloads else None
    manifest = _load_index_manifest()
    if pdf_payloads and (
        manifest is None
        or manifest["source_fingerprint"] != source_fingerprint
    ):
        with st.spinner("Processing PDFs and building dense and sparse indexes..."):
            _, bm25_retriever, source_fingerprint = _process_pdf_payloads(
                pdf_payloads,
                model_name,
                api_key,
            )
            _remember_bm25_retriever(source_fingerprint, bm25_retriever)
        manifest = _load_index_manifest()

    if manifest is None:
        st.warning("Upload PDFs and click 'Submit & Process' before asking a question.")
        return

    vector_store = load_vector_store(api_key)
    if vector_store is None and pdf_docs:
        with st.spinner("Rebuilding the document indexes..."):
            _, bm25_retriever, source_fingerprint = _process_pdf_payloads(
                pdf_payloads,
                model_name,
                api_key,
            )
            _remember_bm25_retriever(source_fingerprint, bm25_retriever)
        vector_store = load_vector_store(api_key)
        manifest = _load_index_manifest()
    if vector_store is None or manifest is None:
        st.warning("The saved vector index is missing. Upload and process the PDFs again.")
        return

    vector_retriever = vector_store.as_retriever(
        search_kwargs={"k": RETRIEVAL_K}
    )
    bm25_retriever = _session_bm25_retriever(manifest["source_fingerprint"])
    retriever = build_hybrid_retriever(
        vector_retriever,
        bm25_retriever,
        bm25_weight=bm25_weight,
        dense_weight=dense_weight,
    )
    if bm25_retriever is None:
        st.warning("BM25 cache is missing; using dense vector search for this question.")
    docs = retrieve_context_documents(retriever, user_question)

    user_output = ""
    response_output = ""
    if model_name=="Google AI": 
        chain = get_conversation("Google AI", vectorstore=vector_store, api_key=api_key)
        response = chain.invoke({"context": docs, "question": user_question})
        user_output = user_question
        response_output = response
        pdf_names = [pdf.name for pdf in pdf_docs] if pdf_docs else []
        conversation_history.append((user_question, response_output, model_name, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), ", ".join(pdf_names)))


    st.markdown(
        f"""
        <style>
            .chat-message {{
                padding: 1.5rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
                display: flex;
            }}
            .chat-message.user {{
                background-color: #2b313e;
            }}
            .chat-message.bot {{
                background-color: #475063;
            }}
            .chat-message .avatar {{
                width: 20%;
            }}
            .chat-message .avatar img {{
                max-width: 78px;
                max-height: 78px;
                border-radius: 50%;
                object-fit: cover;
            }}
            .chat-message .message {{
                width: 80%;
                padding: 0 1.5rem;
                color: #fff;
            }}
            .chat-message .info {{
                font-size: 0.8rem;
                margin-top: 0.5rem;
                color: #ccc;
            }}
        </style>
        <div class="chat-message user">
            <div class="avatar">
                <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
            </div>    
            <div class="message">{user_question}</div>
        </div>
        <div class="chat-message bot">
            <div class="avatar">
                <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp" >
            </div>
            <div class="message">{response_output}</div>
            </div>
            
        """,
        unsafe_allow_html=True
    )
            # <div class="info" style="margin-left: 20px;">Timestamp: {datetime.now()}</div>
            # <div class="info" style="margin-left: 20px;">PDF Name: {", ".join(pdf_names)}</div>
    if len(conversation_history) == 1:
        conversation_history = []
    elif len(conversation_history) > 1 :
        last_item = conversation_history[-1]  # Son öğeyi al
        conversation_history.remove(last_item) 
    for question, answer, model_name, timestamp, pdf_name in reversed(conversation_history):
        st.markdown(
            f"""
            <div class="chat-message user">
                <div class="avatar">
                    <img src="https://i.ibb.co/CKpTnWr/user-icon-2048x2048-ihoxz4vq.png">
                </div>    
                <div class="message">{question}</div>
            </div>
            <div class="chat-message bot">
                <div class="avatar">
                    <img src="https://i.ibb.co/wNmYHsx/langchain-logo.webp" >
                </div>
                <div class="message">{answer}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
                # <div class="info" style="margin-left: 20px;">Timestamp: {timestamp}</div>
                # <div class="info" style="margin-left: 20px;">PDF Name: {pdf_name}</div>

    if len(st.session_state.conversation_history) > 0:
        df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])

        # df = pd.DataFrame(st.session_state.conversation_history, columns=["Question", "Answer", "Timestamp", "PDF Name"])
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()  # Convert to base64
        href = f'<a href="data:file/csv;base64,{b64}" download="conversation_history.csv"><button>Download conversation history as CSV file</button></a>'
        st.sidebar.markdown(href, unsafe_allow_html=True)
        st.markdown("To download the conversation, click the Download button on the left side at the bottom of the conversation.")
    st.snow()



def main():
    st.set_page_config(page_title="Chat with multiple PDFs", page_icon=":books:")
    st.header("Chat with multiple PDFs (v1) :books:")

    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    linkedin_profile_link = "https://www.linkedin.com/in/snsupratim/"
    kaggle_profile_link = "https://www.kaggle.com/snsupratim/"
    github_profile_link = "https://github.com/snsupratim/"

    st.sidebar.markdown(
        f"[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)]({linkedin_profile_link}) "
        f"[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)]({kaggle_profile_link}) "
        f"[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)]({github_profile_link})"
    )



    model_name = st.sidebar.radio("Select the Model:", ( "Google AI"))

    api_key = None

    if model_name == "Google AI":
        api_key = st.sidebar.text_input("Enter your Google API Key:")
        st.sidebar.markdown("Click [here](https://aistudio.google.com/api-keys) to get an API key.")
        
        if not api_key:
            st.sidebar.warning("Please enter your Google API Key to proceed.")
            return

    bm25_weight = st.sidebar.slider(
        "BM25 keyword-search weight",
        min_value=0.0,
        max_value=1.0,
        value=BM25_WEIGHT,
        step=0.05,
    )
    dense_weight = 1.0 - bm25_weight
    st.sidebar.caption(f"Dense vector-search weight: {dense_weight:.2f}")

   
    with st.sidebar:
        st.title("Menu:")
        
        col1, col2 = st.columns(2)
        
        reset_button = col2.button("Reset")
        clear_button = col1.button("Rerun")

        if reset_button:
            st.session_state.conversation_history = []  # Clear conversation history
            st.session_state.user_question = None  # Clear user question input 
            
            
            api_key = None  # Reset Google API key
            pdf_docs = None  # Reset PDF document
            
        else:
            if clear_button:
                if 'user_question' in st.session_state:
                    st.warning("The previous query will be discarded.")
                    st.session_state.user_question = ""  # Temizle
                    if len(st.session_state.conversation_history) > 0:
                        st.session_state.conversation_history.pop()  # Son sorguyu kaldır
                else:
                    st.warning("The question in the input will be queried again.")




        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        processed_pdfs = False
        if st.button("Submit & Process"):
            if pdf_docs:
                with st.spinner("Extracting PDFs and building dense and BM25 indexes..."):
                    chunk_count, bm25_retriever, source_fingerprint = process_pdf_documents(
                        pdf_docs,
                        model_name,
                        api_key,
                    )
                    _remember_bm25_retriever(source_fingerprint, bm25_retriever)
                    processed_pdfs = True
                st.success(f"Processed PDFs into {chunk_count} chunks.")
            else:
                st.warning("Please upload PDF files before processing.")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question and not processed_pdfs:
        user_input(
            user_question,
            model_name,
            api_key,
            pdf_docs,
            st.session_state.conversation_history,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
        )
        st.session_state.user_question = ""  # Clear user question input 

if __name__ == "__main__":
    main()

