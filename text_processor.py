
import re
import streamlit as st
from sentence_transformers import SentenceTransformer


# STEP 1: CLEAN TEXT

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


# STEP 2: SPLIT TEXT INTO CHUNKS

def split_into_chunks(text, chunk_size=120, overlap=30):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]

        chunk_text = " ".join(chunk)

        if chunk_text:
            chunks.append(chunk_text)

        start += chunk_size - overlap

    return chunks


# STEP 3: LOAD MODEL ONLY WHEN REQUIRED

@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedding_model():

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    print("Embedding model loaded successfully!")

    return embedding_model


# STEP 4: PROCESS DOCUMENT

def process_document(extraction_result):

    if extraction_result.get("status") != "success":
        raise ValueError("Document extraction failed")

    model = get_embedding_model()

    document_name = extraction_result.get("file_name")

    records = []
    chunk_texts = []
    chunk_metadata = []

    next_chunk_id = 1

    for page in extraction_result.get("pages", []):

        if page.get("status") != "extracted":
            continue

        page_number = page.get("page_number")

        text = clean_text(page.get("text", ""))

        page_chunks = split_into_chunks(
            text,
            chunk_size=120,
            overlap=30
        )

        for chunk_index, chunk in enumerate(page_chunks):

            chunk_texts.append(chunk)

            chunk_metadata.append({
                "document_name": document_name,
                "page_number": page_number,
                "chunk_index": chunk_index
            })

    if not chunk_texts:
        return []

    # Generate embeddings together in batches

    embeddings = model.encode(
        chunk_texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True
    )

    # Create final records

    for chunk, metadata, embedding in zip(
        chunk_texts,
        chunk_metadata,
        embeddings
    ):

        metadata["embedding_dimension"] = len(embedding)

        record = {
            "chunk_id": next_chunk_id,
            "text": chunk,
            "metadata": metadata,
            "embedding": embedding.tolist()
        }

        records.append(record)
        next_chunk_id += 1

    return records


# STEP 5: DISPLAY RESULTS

def display_records(records):

    print("\nTOTAL CHUNKS:", len(records))

    for record in records:

        print("\n----------------------------")

        print("Chunk ID:", record["chunk_id"])
        print("Text:", record["text"])
        print("Metadata:", record["metadata"])

        print(
            "Embedding Dimensions:",
            len(record["embedding"])
        )

        print(
            "Embedding Preview:",
            record["embedding"][:5]
        )
