from rag import LocalRAG
import time

def test_rag():
    print("Initializing RAG (Extended Client)...")
    try:
        rag = LocalRAG()
        print("RAG initialized.")
    except Exception as e:
        print(f"Failed to initialize RAG: {e}")
        return

    # Ingest verification
    print("\nTesting Multi-format Ingestion...")
    try:
        from reportlab.pdfgen import canvas
        from docx import Document
        import io
        import tempfile
        
        # Test 1: Create dummy PDF
        packet = io.BytesIO()
        can = canvas.Canvas(packet)
        can.drawString(10, 100, "Agentic AI is the future of autonomous software engineering.")
        can.save()
        packet.seek(0)
        
        count, ids = rag.ingest(packet, "dummy.pdf")
        print(f"✓ PDF: Successfully ingested {count} chunks")
        
        # Test 2: Create dummy DOCX
        doc = Document()
        doc.add_paragraph("Machine learning transforms how we process data and make decisions.")
        doc.add_paragraph("Natural language processing enables computers to understand human language.")
        
        docx_stream = io.BytesIO()
        doc.save(docx_stream)
        docx_stream.seek(0)
        
        count, ids = rag.ingest(docx_stream, "dummy.docx")
        print(f"✓ DOCX: Successfully ingested {count} chunks")
        
        # Test 3: Create dummy TXT
        txt_content = """Artificial intelligence is revolutionizing industries worldwide.
Deep learning algorithms power everything from recommendation systems to autonomous vehicles.
The future of AI depends on responsible development and ethical considerations."""
        
        txt_stream = io.BytesIO(txt_content.encode('utf-8'))
        count, ids = rag.ingest(txt_stream, "dummy.txt")
        print(f"✓ TXT: Successfully ingested {count} chunks")
        
        # Test 4: Create dummy EPUB (simple structure)
        try:
            from ebooklib import epub
            
            book = epub.EpubBook()
            book.set_identifier('test123')
            book.set_title('Test Document')
            book.set_language('en')
            
            chapter = epub.EpubHtml(title='Chapter 1', file_name='chapter1.xhtml')
            chapter.content = '<h1>Chapter 1</h1><p>Blockchain technology provides decentralized solutions for trust and transparency in digital transactions.</p>'
            book.add_item(chapter)
            
            book.toc = (chapter,)
            book.add_item(epub.EpubNcx())
            book.add_item(epub.EpubNav())
            
            epub_stream = io.BytesIO()
            epub.write_epub(epub_stream, book, {})
            epub_stream.seek(0)
            
            count, ids = rag.ingest(epub_stream, "dummy.epub")
            print(f"✓ EPUB: Successfully ingested {count} chunks")
        except Exception as e:
            print(f"⚠ EPUB: Failed to create test EPUB - {e}")
            
        print("\n📁 All format tests completed!")
        
        # Test queries for each format
        print("\nTesting document queries...")
        test_queries = [
            ("What is agentic AI?", "AI concepts"),
            ("How does machine learning transform data?", "ML concepts"), 
            ("What is blockchain technology?", "Blockchain concepts")
        ]
        
        for query, topic in test_queries:
            try:
                results = rag.query(query, mode="hybrid")
                print(f"✓ Query '{query}': Found {len(results)} results")
                if results:
                    print(f"  Top result: {results[0]['text'][:50]}...")
            except Exception as e:
                print(f"✗ Query '{query}' failed: {e}")
    except ImportError:
        print("Skipping ingest test (reportlab not installed).")
    except Exception as e:
        print(f"Ingestion Failed: {e}")
        import traceback
        traceback.print_exc()

    print("Testing connection to collection...")
    try:
        # Force refresh info
        rag.collection._info = None
        info = rag.collection.get_info()
        print(f"Collection Info: {info}")
        
        status = rag.collection.indexing_status()
        print(f"Indexing Status: {status}")
    except Exception as e:
        print(f"Failed to get info/status: {e}")

    # Test Query Modes
    time.sleep(2) # Allow indexing to settle
    print("\nTesting Query Modes:")
    
    print("\n=== Testing Search Modes ===")
    test_query = "artificial intelligence and machine learning"
    modes = ["dense", "text", "hybrid"]
    
    for mode in modes:
        print(f"\n--- {mode.upper()} Mode ---")
        try:
            results = rag.query(test_query, mode=mode)
            print(f"Results Found: {len(results)}")
            for i, r in enumerate(results[:3]):  # Show top 3
                 print(f" {i+1}. {r['text'][:60]}... (Score: {r['score']:.3f})")
        except Exception as e:
            print(f"Search Failed: {e}")

if __name__ == "__main__":
    test_rag()
