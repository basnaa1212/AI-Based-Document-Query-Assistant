
import streamlit as st
import numpy as np
import faiss
import time

from document_reader import extract_text
from text_processor import process_document, get_embedding_model

from history_db import (
    init_db,
    save_document,
    save_search_history,
    get_document_history,
    get_search_history
)

from gemini_service import verify_and_answer


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Document Query Assistant",
    page_icon="📄",
    layout="wide"
)

TOP_K = 3
MIN_SIMILARITY_SCORE = 0.35


# ==================================================
# DATABASE INITIALIZATION
# ==================================================

init_db()


# ==================================================
# SESSION STATE
# ==================================================

if "records" not in st.session_state:
    st.session_state.records = []

if "vector_index" not in st.session_state:
    st.session_state.vector_index = None


# ==================================================
# FAISS INDEX CREATION
# ==================================================

def build_faiss_index(records):

    if not records:
        return None

    embeddings = np.array(
        [record["embedding"] for record in records],
        dtype=np.float32
    )

    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return index


# ==================================================
# HELPER: DISPLAY HISTORY VALUES
# ==================================================

def display_history_value(value):

    if isinstance(value, dict):

        for key, item_value in value.items():
            st.write(f"**{key}:**", item_value)

    elif isinstance(value, (list, tuple)):

        for item in value:
            display_history_value(item)

    else:
        st.write(value)


# ==================================================
# APPLICATION TITLE
# ==================================================

st.title("📄 Document Query Assistant")

st.write(
    "Upload PDF or TXT documents, process their contents, "
    "and ask questions using semantic search and AI."
)


# ==================================================
# APPLICATION TABS
# ==================================================

upload_tab, question_tab, history_tab = st.tabs(
    [
        "📁 Upload Documents",
        "🔍 Ask Questions",
        "📚 History"
    ]
)


# ==================================================
# TAB 1: UPLOAD DOCUMENTS
# ==================================================

with upload_tab:

    st.header("Upload Your Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        disabled=not uploaded_files
    ):

        # Create a fresh collection for the current upload batch

        new_records = []

        st.session_state.records = []
        st.session_state.vector_index = None

        for uploaded_file in uploaded_files:

            total_start = time.perf_counter()

            st.subheader(
                f"Processing: {uploaded_file.name}"
            )

            try:

                file_size = uploaded_file.size

                file_type = (
                    uploaded_file.name.split(".")[-1].lower()
                )

                # STEP 1: EXTRACT DOCUMENT TEXT

                extraction_start = time.perf_counter()

                with st.spinner(
                    f"Extracting text from {uploaded_file.name}..."
                ):

                    uploaded_file.seek(0)

                    extraction_result = extract_text(
                        uploaded_file
                    )

                extraction_time = (
                    time.perf_counter() - extraction_start
                )

                if extraction_result.get("status") != "success":

                    st.error("Document extraction failed.")

                    for message in extraction_result.get("messages", []):
                        st.error(message)

                    continue

                # Display OCR and no-text warnings

                for message in extraction_result.get("messages", []):
                    st.warning(message)

                total_pages = extraction_result.get(
                    "total_pages", 0
                )

                st.success(
                    "Document extraction successful!"
                )

                # STEP 2: CHUNKING AND EMBEDDINGS

                embedding_start = time.perf_counter()

                with st.spinner(
                    f"Generating chunks for {uploaded_file.name}..."
                ):

                    records = process_document(
                        extraction_result
                    )

                embedding_time = (
                    time.perf_counter() - embedding_start
                )

                if not records:

                    st.warning(
                        "No extractable text found in this document."
                    )

                    continue

                # STEP 3: SAVE DOCUMENT TO HISTORY

                save_document(
                    file_name=uploaded_file.name,
                    file_type=file_type,
                    file_size_bytes=file_size,
                    total_pages=total_pages,
                    status="success",
                    message="Document processed successfully",
                    records=records
                )

                # STEP 4: ADD CHUNKS TO CURRENT UPLOAD BATCH

                new_records.extend(records)

                total_time = (
                    time.perf_counter() - total_start
                )

                st.success(
                    f"{uploaded_file.name} processed successfully!"
                )

                st.write("Total Pages:", total_pages)

                st.write("Total Chunks:", len(records))

                st.write(
                    f"Extraction Time: {extraction_time:.2f} seconds"
                )

                st.write(
                    f"Chunking and Embedding Time: "
                    f"{embedding_time:.2f} seconds"
                )

                st.write(
                    f"Total Processing Time: {total_time:.2f} seconds"
                )

            except Exception as error:

                st.error(
                    f"Error processing {uploaded_file.name}: {error}"
                )

        # STEP 5: BUILD INDEX FOR CURRENT UPLOAD BATCH

        st.session_state.records = new_records

        st.session_state.vector_index = build_faiss_index(
            new_records
        )


# ==================================================
# TAB 2: ASK QUESTIONS
# ==================================================

with question_tab:

    st.header("Ask Questions About Your Documents")

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What is machine learning?"
    )

    if st.button(
        "Search and Get Answer",
        disabled=not question.strip()
    ):

        if not st.session_state.records:

            st.warning(
                "Please upload and process documents first."
            )

        elif st.session_state.vector_index is None:

            st.warning(
                "No searchable document index is available."
            )

        else:

            total_start = time.perf_counter()

            try:

                # STEP 1: QUESTION EMBEDDING

                query_start = time.perf_counter()

                with st.spinner(
                    "Preparing your question..."
                ):

                    model = get_embedding_model()

                    query_embedding = model.encode(
                        [question],
                        convert_to_numpy=True
                    )

                    query_embedding = np.array(
                        query_embedding,
                        dtype=np.float32
                    )

                    faiss.normalize_L2(
                        query_embedding
                    )

                query_time = (
                    time.perf_counter() - query_start
                )

                # STEP 2: FAISS SEARCH

                search_start = time.perf_counter()

                with st.spinner(
                    "Searching your uploaded documents..."
                ):

                    scores, indices = (
                        st.session_state.vector_index.search(
                            query_embedding,
                            min(
                                TOP_K,
                                len(st.session_state.records)
                            )
                        )
                    )

                search_time = (
                    time.perf_counter() - search_start
                )

                # STEP 3: COLLECT RESULTS

                search_results = []

                for score, index_position in zip(
                    scores[0],
                    indices[0]
                ):

                    if index_position < 0:
                        continue

                    if float(score) < MIN_SIMILARITY_SCORE:
                        continue

                    record = st.session_state.records[
                        int(index_position)
                    ]

                    search_results.append({
                        "text": record["text"],
                        "score": float(score),
                        "metadata": record["metadata"],
                        "chunk_id": record["chunk_id"]
                    })

                # STEP 4: DISPLAY RESULTS

                st.subheader("Most Relevant Results")

                for number, result in enumerate(
                    search_results,
                    start=1
                ):

                    metadata = result["metadata"]

                    with st.expander(
                        f"Result {number} - "
                        f"Similarity: {result['score']:.4f}",
                        expanded=True
                    ):

                        st.write(
                            "**Document:**",
                            metadata.get(
                                "document_name",
                                "Unknown"
                            )
                        )

                        st.write(
                            "**Page Number:**",
                            metadata.get(
                                "page_number",
                                "Unknown"
                            )
                        )

                        st.write(
                            "**Chunk ID:**",
                            result["chunk_id"]
                        )

                        st.write("**Relevant Text:**")

                        st.write(result["text"])

                # STEP 5: EVIDENCE CHECK AND GEMINI

                answer_start = time.perf_counter()

                if not search_results:

                    answer_text = (
                        "I couldn't find sufficient information "
                        "in the currently uploaded documents "
                        "to answer this question."
                    )

                    st.warning(answer_text)

                else:

                    with st.spinner(
                        "Verifying evidence and generating answer..."
                    ):

                        gemini_result = verify_and_answer(
                            question,
                            search_results
                        )

                    answer_status = gemini_result.get(
                        "status"
                    )

                    answer_text = gemini_result.get(
                        "answer",
                        "Unable to generate an answer."
                    )

                    sources = gemini_result.get(
                        "sources",
                        []
                    )

                    if answer_status == "success":

                        st.subheader("🤖 Generated Answer")

                        st.write(answer_text)

                        if sources:

                            st.subheader("📌 Sources")

                            for source in sources:

                                if isinstance(source, dict):

                                    st.write(
                                        f"- {source.get('document_name', 'Unknown')} "
                                        f"(Page {source.get('page_number', 'Unknown')})"
                                    )

                                else:

                                    st.write(source)

                    elif answer_status == "insufficient_evidence":

                        st.warning(answer_text)

                    else:

                        st.error(answer_text)

                answer_time = (
                    time.perf_counter() - answer_start
                )

                # STEP 6: SAVE SEARCH HISTORY

                save_search_history(
                    question,
                    search_results,
                    answer_text
                )

                # STEP 7: PERFORMANCE DETAILS

                total_time = (
                    time.perf_counter() - total_start
                )

                with st.expander(
                    "⏱️ Performance Details"
                ):

                    st.write(
                        f"Question Embedding: {query_time:.2f} seconds"
                    )

                    st.write(
                        f"FAISS Search: {search_time:.4f} seconds"
                    )

                    st.write(
                        f"Answer Generation and Verification: "
                        f"{answer_time:.2f} seconds"
                    )

                    st.write(
                        f"Total Question Time: {total_time:.2f} seconds"
                    )

            except Exception as error:

                st.error(
                    f"An error occurred while answering: {error}"
                )


# ==================================================
# TAB 3: HISTORY
# ==================================================

with history_tab:

    st.header("Document History")

    document_history = get_document_history()

    if document_history:

        st.subheader("Uploaded Documents")

        st.dataframe(
            document_history,
            use_container_width=True
        )

    else:

        st.info(
            "No document history available."
        )

    st.divider()

    st.subheader("Question History")

    search_history = get_search_history()

    if search_history:

        for item in search_history:

            # Handle dictionary history entries

            if isinstance(item, dict):

                question_text = item.get(
                    "question",
                    "Previous question"
                )

                with st.expander(str(question_text)):

                    st.write(
                        "Search Date:",
                        item.get("searched_at", "Unknown")
                    )

                    answer = item.get("answer")

                    if answer:
                        st.write("✨ **Gemini AI Answer:**")
                        st.write(answer)                    

                    results = item.get("results", [])

                    for result in results:

                        if isinstance(result, dict):

                            st.write(
                                result.get(
                                    "relevant_text",
                                    result.get("text", "")
                                )
                            )

                            st.write(
                                "Similarity Score:",
                                result.get(
                                    "similarity_score",
                                    result.get("score", "Unknown")
                                )
                            )

                        else:

                            display_history_value(result)

            # Handle tuple history entries safely

            elif isinstance(item, tuple):

                with st.expander(
                    f"Previous search: {str(item[0])[:100]}"
                ):

                    st.write(
                        "Stored database record:"
                    )

                    display_history_value(item)

            else:

                st.write(item)

    else:

        st.info(
            "No question history available."
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Document Query Assistant | Semantic Search | "
    "FAISS | Gemini Evidence Verification"
)
