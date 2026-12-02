
import sqlite3
import json
import os


# DATABASE LOCATION

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(
    BASE_DIR,
    "document_history.db"
)


# STEP 1: INITIALIZE DATABASE

def init_db():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("PRAGMA foreign_keys = ON")

        cursor = conn.cursor()

        # DOCUMENT HISTORY

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_type TEXT,
                file_size_bytes INTEGER,
                total_pages INTEGER,
                status TEXT,
                chunks_count INTEGER DEFAULT 0,
                message TEXT,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # CHUNK STORAGE

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                text TEXT NOT NULL,
                metadata TEXT NOT NULL,
                embedding TEXT NOT NULL,

                FOREIGN KEY (document_id)
                REFERENCES documents(id)
            )
        """)

        # QUESTION HISTORY

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT,
                searched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # UPDATE EXISTING DATABASE IF NEEDED

        columns = [
            row[1] for row in cursor.execute(
                "PRAGMA table_info(search_history)"
            ).fetchall()
        ]

        if "answer" not in columns:
            cursor.execute("""
                ALTER TABLE search_history
                ADD COLUMN answer TEXT
            """)

        # SEARCH RESULT HISTORY

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                search_id INTEGER NOT NULL,
                chunk_id INTEGER,
                document_name TEXT,
                page_number INTEGER,
                similarity_score REAL,
                relevant_text TEXT,

                FOREIGN KEY (search_id)
                REFERENCES search_history(id)
            )
        """)

        conn.commit()


# STEP 2: SAVE DOCUMENT AND ITS CHUNKS

def save_document(
    file_name,
    file_type,
    file_size_bytes,
    total_pages,
    status,
    message,
    records
):

    saved_records = []

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("PRAGMA foreign_keys = ON")

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO documents (
                file_name,
                file_type,
                file_size_bytes,
                total_pages,
                status,
                chunks_count,
                message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            file_name,
            file_type,
            file_size_bytes,
            total_pages,
            status,
            len(records),
            message
        ))

        document_id = cursor.lastrowid

        for record in records:

            metadata_json = json.dumps(
                record["metadata"]
            )

            embedding_json = json.dumps(
                record["embedding"]
            )

            cursor.execute("""
                INSERT INTO chunks (
                    document_id,
                    text,
                    metadata,
                    embedding
                )
                VALUES (?, ?, ?, ?)
            """, (
                document_id,
                record["text"],
                metadata_json,
                embedding_json
            ))

            saved_records.append({
                "chunk_id": cursor.lastrowid,
                "text": record["text"],
                "metadata": record["metadata"],
                "embedding": record["embedding"]
            })

        conn.commit()

    return saved_records


# STEP 3: LOAD ALL SAVED CHUNKS

def load_all_chunks():

    records = []

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                id,
                text,
                metadata,
                embedding
            FROM chunks
            ORDER BY id
        """)

        rows = cursor.fetchall()

        for row in rows:

            records.append({
                "chunk_id": row[0],
                "text": row[1],
                "metadata": json.loads(row[2]),
                "embedding": json.loads(row[3])
            })

    return records


# STEP 4: SAVE QUESTION, GEMINI ANSWER AND SEARCH RESULTS

def save_search_history(question, results, answer=None):

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO search_history (question, answer)
            VALUES (?, ?)
        """, (question, answer))

        search_id = cursor.lastrowid

        for result in results:

            metadata = result["metadata"]

            cursor.execute("""
                INSERT INTO search_results (
                    search_id,
                    chunk_id,
                    document_name,
                    page_number,
                    similarity_score,
                    relevant_text
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                search_id,
                result["chunk_id"],
                metadata.get("document_name"),
                metadata.get("page_number"),
                result["score"],
                result["text"]
            ))

        conn.commit()


# STEP 5: GET DOCUMENT HISTORY

def get_document_history():

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                id,
                file_name,
                file_type,
                file_size_bytes,
                total_pages,
                status,
                chunks_count,
                message,
                uploaded_at
            FROM documents
            ORDER BY id DESC
        """)

        return cursor.fetchall()


# STEP 6: GET QUESTION AND SEARCH HISTORY

def get_search_history():

    history = []

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, question, answer, searched_at
            FROM search_history
            ORDER BY id DESC
            LIMIT 50
        """)

        searches = cursor.fetchall()

        for search in searches:

            search_id = search[0]

            cursor.execute("""
                SELECT
                    chunk_id,
                    document_name,
                    page_number,
                    similarity_score,
                    relevant_text
                FROM search_results
                WHERE search_id = ?
                ORDER BY id
            """, (search_id,))

            results = cursor.fetchall()

            history.append({
                "search_id": search[0],
                "question": search[1],
                "answer": search[2],
                "searched_at": search[3],
                "results": results
            })

    return history
