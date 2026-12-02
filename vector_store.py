import io


import os
import json
import faiss
import numpy as np

from document_reader import extract_text
from text_processor import process_document, get_embedding_model


# STORAGE PATHS

STORE_FOLDER = "vector_database"
INDEX_PATH = os.path.join(STORE_FOLDER, "document_index.faiss")
METADATA_PATH = os.path.join(STORE_FOLDER, "chunk_metadata.json")


# STEP 1: CREATE FAISS INDEX

def create_vector_index(records):

    if not records:
        raise ValueError("No document chunks available.")

    embeddings = np.array(
        [record["embedding"] for record in records],
        dtype="float32"
    )

    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("\nFAISS index created successfully!")
    print("Total vectors:", index.ntotal)

    return index


# STEP 2: SAVE INDEX AND METADATA

def save_vector_store(index, records):

    os.makedirs(STORE_FOLDER, exist_ok=True)

    # Save FAISS index
    faiss.write_index(index, INDEX_PATH)

    # Save chunk text and metadata
    saved_records = []

    for record in records:

        saved_records.append({
            "chunk_id": record["chunk_id"],
            "text": record["text"],
            "metadata": record["metadata"]
        })

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(saved_records, file, indent=4)

    print("\nVector database saved successfully!")
    print("Index file:", INDEX_PATH)
    print("Metadata file:", METADATA_PATH)


# STEP 3: LOAD SAVED INDEX

def load_vector_store():

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("No saved FAISS index found.")

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError("No saved metadata found.")

    index = faiss.read_index(INDEX_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    print("\nSaved vector database loaded!")
    print("Total vectors:", index.ntotal)

    if index.ntotal != len(records):
        raise ValueError("Index and metadata counts do not match.")

    return index, records


# STEP 4: SEMANTIC SEARCH

def search_documents(question, index, records, top_k=3):

    model = get_embedding_model()
    question_embedding = model.encode([question])

    question_embedding = np.array(
        question_embedding,
        dtype="float32"
    )

    faiss.normalize_L2(question_embedding)

    scores, indices = index.search(
        question_embedding,
        min(top_k, len(records))
    )

    print("\nQUESTION:", question)
    print("\nMOST RELEVANT RESULTS:")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if idx == -1:
            continue

        record = records[idx]

        print("\n----------------------------")
        print("Rank:", rank)
        print("Similarity Score:", round(float(score), 4))
        print("Chunk ID:", record["chunk_id"])
        print("Page Number:", record["metadata"]["page_number"])
        print("Document:", record["metadata"]["document_name"])
        print("Text:", record["text"])


# STEP 5: PROCESS A NEW PDF

def create_database_from_pdf():

    file_path = input("\nEnter PDF file path: ").strip().strip('"')

    try:

        with open(file_path, "rb") as pdf_file:

            pdf_data = pdf_file.read()
            uploaded_file = io.BytesIO(pdf_data)
            uploaded_file.name = file_path
            uploaded_file.size = len(pdf_data)

            extraction_result = extract_text(uploaded_file)

            if extraction_result["status"] != "success":
                print("\nExtraction failed:")
                print(extraction_result["messages"])
                return

            print("\nPDF extraction successful!")

            records = process_document(extraction_result)

            print("\nTotal chunks:", len(records))

            if not records:
                print("No extractable text chunks found.")
                return

            index = create_vector_index(records)

            save_vector_store(index, records)

    except FileNotFoundError:
        print("\nPDF file not found.")

    except Exception as error:
        print("\nError:", error)


# STEP 6: MAIN PROGRAM

if __name__ == "__main__":

    print("\nDOCUMENT QUERY ASSISTANT")

    print("\n1. Create database from a new PDF")
    print("2. Search an existing database")

    choice = input("\nEnter your choice (1 or 2): ").strip()

    try:

        if choice == "1":

            create_database_from_pdf()

        elif choice == "2":

            index, records = load_vector_store()

            question = input("\nEnter your question: ")

            search_documents(
                question,
                index,
                records,
                top_k=3
            )

        else:

            print("\nInvalid choice.")

    except Exception as error:

        print("\nError:", error)
