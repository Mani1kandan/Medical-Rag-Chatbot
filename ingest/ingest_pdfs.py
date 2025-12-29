"""
PDF Ingestion Script

This script:
1. Loads PDFs from a user-provided folder
2. Extracts text chunks
3. Extracts images from PDFs
4. Generates embeddings
5. Stores everything in MongoDB

Usage:
python ingest/ingest_pdfs.py \
  --pdf_dir "/path/to/pdfs" \
  --mongo_url "mongodb+srv://<username>:<password>@cluster.mongodb.net/" \
  --db_name "medical_devices" \
  --collection_name "documents"
"""

import os
import argparse
import fitz
from pymongo import MongoClient
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_classic.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer



def extract_images(pdf_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    image_metadata = []

    for file in os.listdir(pdf_dir):
        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(pdf_dir, file)
        pdf_name = os.path.splitext(file)[0]
        pdf = fitz.open(pdf_path)

        for page_index in range(len(pdf)):
            page = pdf[page_index]
            images = page.get_images(full=True)

            for img_index, img in enumerate(images, start=1):
                xref = img[0]
                base_image = pdf.extract_image(xref)

                image_bytes = base_image["image"]
                image_ext = base_image["ext"]

                image_filename = f"{pdf_name}_page{page_index+1}_img{img_index}.{image_ext}"
                image_path = os.path.join(output_dir, image_filename)

                with open(image_path, "wb") as f:
                    f.write(image_bytes)

                image_metadata.append({
                    "pdf": pdf_name,
                    "page": page_index + 1,
                    "image_path": image_path
                })

    return image_metadata



def chunk_pdfs(pdf_dir: str):
    texts = []
    metadata = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    for file in os.listdir(pdf_dir):
        if not file.lower().endswith(".pdf"):
            continue

        pdf_path = os.path.join(pdf_dir, file)
        pdf_name = os.path.splitext(file)[0]

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()

        chunks = splitter.split_documents(pages)

        for chunk in chunks:
            texts.append(chunk.page_content)
            metadata.append({
                "pdf": pdf_name,
                "page": chunk.metadata.get("page", 0) + 1
            })

    return texts, metadata



def store_embeddings(
    texts,
    metadata,
    image_metadata,
    mongo_url,
    db_name,
    collection_name
):
    model = SentenceTransformer("thenlper/gte-base")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    client = MongoClient(mongo_url)
    collection = client[db_name][collection_name]

    collection.delete_many({})

    documents = []

    for idx, (text, meta) in enumerate(zip(texts, metadata)):
        matched_images = [
            img["image_path"]
            for img in image_metadata
            if img["pdf"] == meta["pdf"] and img["page"] == meta["page"]
        ]

        documents.append({
            "chunk_id": idx,
            "pdf": meta["pdf"],
            "page": meta["page"],
            "text": text,
            "embedding": embeddings[idx],
            "images": matched_images
        })

    collection.insert_many(documents)
    print(f"Inserted {len(documents)} chunks into MongoDB")



def main():
    parser = argparse.ArgumentParser(description="PDF Ingestion for Medical RAG Chatbot")
    parser.add_argument("--pdf_dir", required=True, help="Folder containing PDF manuals")
    parser.add_argument("--mongo_url", required=True, help="MongoDB connection URL")
    parser.add_argument("--db_name", default="medical_devices_github_project", help="Database name")
    parser.add_argument("--collection_name", default="github_project_documents", help="Collection name")
    parser.add_argument("--image_dir", default="extracted_images", help="Image output directory")

    args = parser.parse_args()

    print("Extracting images...")
    image_metadata = extract_images(args.pdf_dir, args.image_dir)

    print("Chunking PDFs...")
    texts, metadata = chunk_pdfs(args.pdf_dir)

    print("Storing embeddings in MongoDB...")
    store_embeddings(
        texts,
        metadata,
        image_metadata,
        args.mongo_url,
        args.db_name,
        args.collection_name
    )

    print("Ingestion completed successfully")


if __name__ == "__main__":
    main()
