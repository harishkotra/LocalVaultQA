import json
import requests
from cosdata import Client
from cosdata.api.collections import Collection
import ollama
from PyPDF2 import PdfReader
import io
import uuid
from typing import List, Dict, Any
from docx import Document
from ebooklib import epub
from ebooklib.utils import debug
import zipfile
import xml.etree.ElementTree as ET

class ExtendedCosdataClient(Client):
    """
    Subclass to override create_collection and enable store_raw_text.
    """

    def create_collection(
        self,
        name: str,
        dimension: int = 1024,
        description: str = None,
        dense_vector: Dict[str, Any] = None,
        sparse_vector: Dict[str, Any] = None,
        tf_idf_options: Dict[str, Any] = None,
    ) -> Collection:
        self._ensure_session()
        url = f"{self.base_url}/collections"
        data = {
            "name": name,
            "description": description,
            "dense_vector": dense_vector or {"enabled": True, "dimension": dimension},
            "sparse_vector": sparse_vector or {"enabled": False},
            "tf_idf_options": tf_idf_options or {"enabled": False},
            "config": {"max_vectors": None, "replication_factor": None},
            "store_raw_text": True, # Enabled!
        }
        response = requests.post(
            url,
            headers=self._get_headers(),
            data=json.dumps(data),
            verify=self.verify_ssl,
        )
        if response.status_code not in [200, 201]:
             # If it already exists, we might get an error.
             # If "already exists", we ignore.
             if "already exists" in response.text.lower():
                 return Collection(self, name)
             raise Exception(f"Failed to create collection: {response.text}")
        return Collection(self, name)

class DocumentParser:
    """
    Unified document parser for PDF, DOCX, TXT, and EPUB files.
    """
    
    @staticmethod
    def extract_text(file_obj: io.BytesIO, filename: str) -> str:
        """
        Extract text from various document formats.
        """
        file_extension = filename.lower().split('.')[-1]
        
        try:
            if file_extension == 'pdf':
                return DocumentParser._extract_pdf_text(file_obj)
            elif file_extension == 'docx':
                return DocumentParser._extract_docx_text(file_obj)
            elif file_extension == 'txt':
                return DocumentParser._extract_txt_text(file_obj)
            elif file_extension == 'epub':
                return DocumentParser._extract_epub_text(file_obj)
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
        except Exception as e:
            print(f"Error extracting text from {filename}: {e}")
            raise e
    
    @staticmethod
    def _extract_pdf_text(file_obj: io.BytesIO) -> str:
        """Extract text from PDF using PyPDF2."""
        text = ""
        reader = PdfReader(file_obj)
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    @staticmethod
    def _extract_docx_text(file_obj: io.BytesIO) -> str:
        """Extract text from DOCX using python-docx."""
        text = ""
        # Save to temporary file and load with docx
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp:
            tmp.write(file_obj.read())
            tmp.flush()
            
            doc = Document(tmp.name)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"
            
            return text
    
    @staticmethod
    def _extract_txt_text(file_obj: io.BytesIO) -> str:
        """Extract text from plain text file."""
        file_obj.seek(0)
        text = file_obj.read().decode('utf-8', errors='ignore')
        return text
    
    @staticmethod
    def _extract_epub_text(file_obj: io.BytesIO) -> str:
        """Extract text from EPUB using ebooklib."""
        text = ""
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix='.epub') as tmp:
            tmp.write(file_obj.read())
            tmp.flush()
            
            book = epub.read_epub(tmp.name)
            for item in book.get_items():
                if item.get_type() == epub.ITEM_DOCUMENT:
                    # Extract text from HTML/XHTML content
                    content = item.get_content().decode('utf-8', errors='ignore')
                    # Simple HTML tag removal
                    import re
                    content = re.sub(r'<[^>]+>', '', content)
                    text += content + "\n"
            
            return text

class LocalRAG:
    """
    Local RAG implementation using Ollama for embeddings/generation
    and Cosdata for vector storage/retrieval.
    """
    def __init__(self, cosdata_host: str = "http://localhost:8443"):
        self.client = ExtendedCosdataClient(
            host=cosdata_host,
            username="admin", 
            password="my_secure_password"
        )
        self.collection_name = "rag_docs_v3"
        self.collection = self._ensure_collection()
        self._ensure_indices()

    def _ensure_collection(self):
        """Creates or gets the collection."""
        try:
            return self.client.create_collection(
                name=self.collection_name, 
                dimension=768,
                description="RAG Docs",
                dense_vector={"enabled": True, "dimension": 768},
                sparse_vector={"enabled": True}, # Enable for potential sparse usage
                tf_idf_options={"enabled": True} # Enable for BM25
            )
        except Exception:
            # If exists, get it
            return self.client.get_collection(self.collection_name)

    def _ensure_indices(self):
        """Create HNSW, Sparse, and TF-IDF indices."""
        try:
            # Dense HNSW Index
            self.collection.create_index(
                distance_metric="cosine", 
                num_layers=16, 
                ef_construction=128
            )
            print("Dense Index created.")
        except: pass

        try:
            # TF-IDF Index (BM25)
            self.collection.create_tf_idf_index(name="text_index")
            print("TF-IDF Index created.")
        except: pass
        
        # We could create sparse index if we had sparse vectors, but we'll stick to Hybrid = Dense + Text for now.

    def ingest(self, file_obj: io.BytesIO, filename: str) -> tuple[int, list[str]]:
        try:
            text = DocumentParser.extract_text(file_obj, filename)
        except Exception as e:
            print(f"Error reading document: {e}")
            raise e

        chunk_size = 512
        overlap = 50
        chunks = []
        ids = [] # Track IDs
        for i in range(0, len(text), chunk_size - overlap):
            chunks.append(text[i:i + chunk_size])

        # Using transaction for atomic upsert
        count = 0
        with self.collection.transaction() as txn:
            for i, chunk in enumerate(chunks):
                # Embed chunk
                response = ollama.embeddings(model="nomic-embed-text", prompt=chunk)
                embedding = response["embedding"]
                
                # Upsert structure:
                # We need to pass 'vector' but also 'text' for TF-IDF if 'store_raw_text' works as expected.
                # Since SDK upsert logic is strict on schema, we pass it in metadata and hope server indexes it 
                # OR we inspect if we can pass a top-level "text" field.
                # Based on 'store_raw_text', the server likely looks for a "text" field in the object.
                # The SDK 'upsert' sends a dict. Let's send "text" at top level alongside "values".
                
                vector_payload = {
                    "id": f"{filename}_{i}_{str(uuid.uuid4())[:8]}",
                    "dense_values": embedding,
                    "metadata": {
                        "source": filename,
                        "chunk_id": i,
                        "text": chunk # Keep in metadata for retrieval
                    },
                    "text": chunk # For TF-IDF indexing (experimental guess based on store_raw_text)
                }
                
                ids.append(vector_payload["id"])
                txn.upsert_vector(vector_payload)
                count += 1
                
        # Return count and list of IDs for verification
        return count, ids


    def query(self, question: str, top_k: int = 5, mode: str = "hybrid") -> List[Dict]:
        """
        Search with customizable mode: 'dense', 'text', 'hybrid'.
        """
        results = []
        try:
            if mode == "dense":
                response = ollama.embeddings(model="nomic-embed-text", prompt=question)
                query_vector = response["embedding"]
                search_res = self.collection.search.dense(query_vector=query_vector, top_k=top_k, return_raw_text=True)
                results = self._parse_results(search_res, "dense")

            elif mode == "text":
                search_res = self.collection.search.text(query_text=question, top_k=top_k, return_raw_text=True)
                results = self._parse_results(search_res, "text")

            elif mode == "hybrid":
                # Manual Hybrid Search (Client-Side)
                # 1. Dense Search
                response = ollama.embeddings(model="nomic-embed-text", prompt=question)
                query_vector = response["embedding"]
                dense_res = self.collection.search.dense(query_vector=query_vector, top_k=top_k * 2, return_raw_text=True) 
                dense_hits = self._parse_results(dense_res, "dense")

                # 2. Text Search
                text_res = self.collection.search.text(query_text=question, top_k=top_k * 2, return_raw_text=True) # return raw text for dedupe key
                text_hits = self._parse_results(text_res, "text")

                # 3. Reciprocal Rank Fusion (RRF)
                k = 60
                scores = {}
                doc_map = {}

                for rank, hit in enumerate(dense_hits):
                    # Key by text content for deduplication if IDs missing
                    key = hit.get("text")
                    if not key: continue
                    doc_map[key] = hit
                    scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank + 1))

                for rank, hit in enumerate(text_hits):
                    key = hit.get("text")
                    if not key: continue
                    if key not in doc_map: doc_map[key] = hit 
                    scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank + 1))

                # Sort by RRF score
                merged_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
                results = [doc_map[key] for key in merged_keys]
                
                # Assign hybrid type and score
                for res in results:
                    res["type"] = "hybrid"
                    res["score"] = scores[res["text"]]

        except Exception as e:
            print(f"Search failed: {e}")
            import traceback
            traceback.print_exc()
        
        return results

    def _parse_results(self, search_res, source_type):
        parsed = []
        hits = search_res.get("results", []) if isinstance(search_res, dict) else search_res
        
        for hit in hits:
            # Hit is likely a dict now since it came from json()
            metadata = hit.get("metadata", {})
            text = metadata.get("text") or hit.get("text") or ""
            parsed.append({
                "score": hit.get("score", 0),
                "text": text,
                "source": metadata.get("source", "unknown"),
                "type": source_type
            })
        return parsed

    def generate(self, question: str, context_results: List[Dict]) -> str:
        if not context_results:
            return "No context found."

        context_str = "\n\n".join([f"[Source: {r['source']}] {r['text']}" for r in context_results])
        prompt = f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer with citations."
        
        response = ollama.generate(model="gemma3:12b", prompt=prompt)
        return response["response"]
