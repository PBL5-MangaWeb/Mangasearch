import sys
import os
from PIL import Image
from sentence_transformers import SentenceTransformer
import chromadb

try:
    # =========================
    # ARGS
    # =========================
    if len(sys.argv) < 5:
        print("ERROR: Missing arguments")
        sys.exit(1)

    image_path = sys.argv[1]
    manga_id = sys.argv[2]
    chapter_id = sys.argv[3]
    page_image_id = sys.argv[4]

    # Validate image exists
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found: {image_path}")
        sys.exit(1)

    # =========================
    # MODEL
    # =========================
    print("Loading CLIP model...")
    model = SentenceTransformer('clip-ViT-B-32')

    # =========================
    # DB
    # =========================
    # Use absolute path
    db_path = os.path.abspath("ai/manga_db")
    os.makedirs(db_path, exist_ok=True)

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(
        name="manga_collection"
    )

    # =========================
    # IMAGE
    # =========================
    print(f"Processing image: {image_path}")
    img = Image.open(image_path).convert("RGB")
    embedding = model.encode(img).tolist()

    # =========================
    # SAFE UNIQUE ID
    # =========================
    safe_id = f"{manga_id}_{chapter_id}_{page_image_id}"

    # =========================
    # ADD TO CHROMA
    # =========================
    collection.add(
        ids=[safe_id],
        embeddings=[embedding],
        metadatas=[{
            "manga_id": manga_id,
            "chapter_id": chapter_id,
            "page_image_id": page_image_id,
            "image_path": image_path
        }]
    )

    print("INDEX_SUCCESS")

except Exception as ex:
    print(f"ERROR: {str(ex)}")
    sys.exit(1)