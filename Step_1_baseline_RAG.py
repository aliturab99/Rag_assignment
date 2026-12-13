import glob
import os
from dotenv import load_dotenv
from langchain_text_splitters import (MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter)
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

headers_to_split_on = [
    ("#", "Header_1"),
    ("##", "Header_2"),
    ("###", "Header_3")
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on,
    strip_headers=False
)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

all_chunks = []
docs_folder = "data"

for file_path in glob.glob(os.path.join(docs_folder, "*.md")):
    print(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        markdown_text = f.read()
    header_splits = markdown_splitter.split_text(markdown_text)
    final_chunks = text_splitter.split_documents(header_splits)

    file_name = os.path.basename(file_path)

    for chunk in final_chunks:
        # Combine available headers into a single readable 'section' path
        sections = [
            chunk.metadata[k]
            for k in ["Header_1", "Header_2", "Header_3"]
            if k in chunk.metadata
        ]
        chunk.metadata["source"] = file_name
        chunk.metadata["section"] = " > ".join(sections) if sections else "Introduction"
        all_chunks.append(chunk)

print(f"Total chunks created: {len(all_chunks)}\n")
if all_chunks:
    print("Sample Chunk Metadata:", all_chunks[0].metadata)
    print("Sample Chunk Content:\n", all_chunks[0].page_content[:200], "...")


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

faiss_index = FAISS.from_documents(
    documents=all_chunks,
    embedding=embeddings,
)
faiss_path = "./faiss_index"
faiss_index.save_local(faiss_path)
print(f"FAISS index saved to {faiss_path}")

loaded_faiss = FAISS.load_local(
    faiss_path,
    embeddings,
    allow_dangerous_deserialization=True,  # Required by LangChain to load local pickle metadata
)

results = loaded_faiss.similarity_search("How do I set timeouts?", k=2)
for doc in results:
    print(f"\nSource: {doc.metadata['source']} | Section: {doc.metadata['section']}")
