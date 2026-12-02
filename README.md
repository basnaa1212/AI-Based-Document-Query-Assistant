
# AI-Based Document Query Assistant

## 1. Project Overview

The AI-Based Document Query Assistant is a project
that allows users to upload documents and ask questions
about their content.

The system processes the uploaded documents, searches
for relevant information and uses Gemini AI to generate
answers based on the available document content.

## 2. Project Objectives

- Allow users to upload PDF documents.
- Extract and process document text.
- Divide text into smaller chunks.
- Find relevant information using vector search.
- Generate answers using Gemini AI.
- Maintain document and question history.

## 3. Technologies Used

- Python
- Streamlit
- NumPy
- FAISS
- PDFPlumber
- Sentence Transformers
- Google Gemini API

## 4. Main Project Files

| File | Purpose |
|---|---|
| app.py | Main application |
| document_reader.py | Reads uploaded documents |
| text_processor.py | Processes and divides text |
| vector_store.py | Stores and searches document vectors |
| gemini_service.py | Handles Gemini AI responses |
| history_db.py | Manages document and question history |
| requirements.txt | Lists project dependencies |

## 5. Working Process

1. User uploads a document.
2. The system extracts its text.
3. Text is divided into smaller chunks.
4. Embeddings are generated.
5. FAISS searches for relevant content.
6. Gemini AI generates an answer using the retrieved content.
7. Document and question history can be accessed.

## 6. Installation

Install the required dependencies:

    pip install -r requirements.txt

## 7. Running the Application

Run the Streamlit application using:

    streamlit run app.py

A valid Gemini API key is required for AI-powered
question answering. Keep the API key private and
configure it through the supported secrets mechanism.

## 8. Team Responsibilities

- Member 1: Document upload and PDF reading.
- Member 2: AI integration and question answering.
- Member 3: User interface and design.
- Member 4: Testing, debugging and documentation.

## 9. Current Project Status

The submitted work from Members 1 and 2 has undergone
module testing and initial integration testing.

Member 3's contribution and final integration are
pending.

Complete project testing will be performed after all
team contributions have been integrated.

## 10. Testing

Initial testing included:

- Python syntax and module import checks.
- PDF text extraction.
- Text chunking and embedding generation.
- FAISS vector search.
- Gemini API integration.
- Document and question history.
- Streamlit application launch.
- Relevant and irrelevant question testing.
