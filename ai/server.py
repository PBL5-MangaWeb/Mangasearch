from fastapi.responses import JSONResponse, FileResponse
from typing import Optional, List
from sentence_transformers import SentenceTransformer
import chromadb
import os
import json
import uuid
from io import BytesIO

import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from paddleocr import PaddleOCR
from gtts import gTTS

app = FastAPI(title="Manga AI Service")

# Global objects to be initialized on startup
model = None
client = None
collection = None

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "manga_db"))
COLLECTION_NAME = "manga_collection"

ocr_cache = {}

LANG_MAP = {
    "ja": "japan",
    "japan": "japan",
    "en": "en",
    "vi": "vi",
    "ko": "korean",
    "zh": "ch",
}


def get_ocr(lang: str):
    paddle_lang = LANG_MAP.get((lang or "en").lower(), "en")

    if paddle_lang not in ocr_cache:
        ocr_cache[paddle_lang] = PaddleOCR(
            lang=paddle_lang,
            device="cpu"
        )

    return ocr_cache[paddle_lang]


def to_dict(obj):
    if obj is None:
        return {}

    if isinstance(obj, dict):
        return obj

    # PaddleOCR 3.x result objects may expose json() or json property
    for attr in ("json", "result", "data", "res"):
        if hasattr(obj, attr):
            val = getattr(obj, attr)
            try:
                val = val() if callable(val) else val
            except Exception:
                continue
            if isinstance(val, dict):
                return val

    try:
        return vars(obj)
    except Exception:
        return {}


def extract_ocr_items(paddle_result):
    """
    Normalize PaddleOCR 3.x result into:
    [
        {"text": str, "confidence": float, "x": float},
        ...
    ]
    """
    texts = []

    if not paddle_result:
        return texts

    for page in paddle_result:
        page_data = to_dict(page)

        rec_texts = page_data.get("rec_texts", []) or []
        rec_scores = page_data.get("rec_scores", []) or []
        rec_polys = page_data.get("rec_polys", []) or []

        for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
            if text is None or str(text).strip() == "":
                continue

            try:
                x_center = float(np.mean([p[0] for p in poly]))
            except Exception:
                x_center = 0.0

            texts.append({
                "text": str(text),
                "confidence": float(score),
                "x": x_center
            })

    return texts


@app.post("/ocr")
async def ocr_images(
        files: List[UploadFile] = File(...),
        language: str = Form("ja"),
        direction: str = Form("rtl")
):
    """
    language:
        ja = Japanese
        en = English
        vi = Vietnamese

    direction:
        ltr = left to right
        rtl = right to left
    """
    try:
        ocr = get_ocr(language)
        response = []

        for file in files:
            image_bytes = await file.read()

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            image_np = np.array(image)

            result = ocr.predict(
                image_np,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True
            )

            texts = extract_ocr_items(result)

            if direction.lower() == "rtl":
                texts.sort(key=lambda x: x["x"], reverse=True)
            else:
                texts.sort(key=lambda x: x["x"])

            merged_text = " ".join(item["text"] for item in texts)

            # ===== DEBUG LOG =====
            print("\n" + "=" * 60)
            print(f"FILE: {file.filename}")
            print("-" * 60)

            if len(texts) == 0:
                print("No text detected")
            else:
                for index, item in enumerate(texts, start=1):
                    print(
                        f"{index}. "
                        f"[{item['confidence']:.2f}] "
                        f"{item['text']}"
                    )

            print("-" * 60)
            print("MERGED TEXT:")
            print(merged_text)
            print("=" * 60 + "\n")
            # =====================

            response.append({
                "fileName": file.filename,
                "text": merged_text,
                "items": texts
            })

        return {
            "success": True,
            "results": response
        }

    except Exception as ex:
        print(f"OCR ERROR: {str(ex)}")
        raise HTTPException(
            status_code=500,
            detail=str(ex)
        )


@app.on_event("startup")
def startup_event():
    global model, client, collection

    # Ensure DB path exists
    os.makedirs(DB_PATH, exist_ok=True)

    # Load model (this may take time on first run)
    model = SentenceTransformer('clip-ViT-B-32')

    # Init chroma
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Warm up OCR models
    get_ocr("ja")
    get_ocr("en")
    get_ocr("vi")


@app.post("/index")
async def index_image(
    file: UploadFile = File(...),
    manga_id: str = Form(...),
    chapter_id: str = Form(...),
    page_image_id: str = Form(...),
):
    """Index a single image into Chroma."""
    if model is None or collection is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    contents = await file.read()
    try:
        img = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as ex:
        raise HTTPException(status_code=400, detail=f"Invalid image: {ex}")

    embedding = model.encode(
        img,
        normalize_embeddings=True
    ).tolist()

    safe_id = f"{manga_id}_{chapter_id}_{page_image_id}"

    try:
        collection.add(
            ids=[safe_id],
            embeddings=[embedding],
            metadatas=[{
                "manga_id": manga_id,
                "chapter_id": chapter_id,
                "page_image_id": page_image_id,
                "filename": file.filename
            }]
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to add to Chroma: {ex}")

    return JSONResponse({"status": "ok", "id": safe_id})


def generate_query_variants(img: Image.Image):
    """
    Tạo nhiều crop khác nhau để tăng khả năng tìm ảnh:
    - ảnh gốc
    - crop giữa
    - crop góc
    - crop panel nhỏ
    """
    w, h = img.size
    variants = [img]

    # Crop giữa
    for scale in [0.9, 0.75, 0.6]:
        nw = int(w * scale)
        nh = int(h * scale)

        left = (w - nw) // 2
        top = (h - nh) // 2

        crop = img.crop((left, top, left + nw, top + nh))
        variants.append(crop)

    # Crop góc và vùng overlap
    positions = [
        (0, 0),
        (0.35, 0),
        (0, 0.35),
        (0.35, 0.35)
    ]

    crop_w = int(w * 0.65)
    crop_h = int(h * 0.65)

    for px, py in positions:
        left = int((w - crop_w) * px)
        top = int((h - crop_h) * py)

        crop = img.crop((
            left,
            top,
            left + crop_w,
            top + crop_h
        ))

        variants.append(crop)

    return variants


@app.post("/search")
async def search_image(
    file: UploadFile = File(...),
    allowed_ids: Optional[str] = Form(None),
    n_results: int = Form(10),
    threshold: float = Form(1.2)
):
    """
    Search mạnh hơn:
    - hỗ trợ ảnh crop nhỏ
    - hỗ trợ panel manga
    - multi-crop search
    """
    if model is None or collection is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    contents = await file.read()

    try:
        img = Image.open(BytesIO(contents)).convert("RGB")
    except Exception as ex:
        raise HTTPException(status_code=400, detail=f"Invalid image: {ex}")

    variants = generate_query_variants(img)

    embeddings = []
    for v in variants:
        emb = model.encode(
            v,
            normalize_embeddings=True
        ).tolist()
        embeddings.append(emb)

    query_params = {
        "query_embeddings": embeddings,
        "n_results": max(20, n_results * 3)
    }

    if allowed_ids:
        try:
            allowed_list = json.loads(allowed_ids)
            if isinstance(allowed_list, list) and len(allowed_list) > 0:
                query_params["where"] = {
                    "manga_id": {
                        "$in": allowed_list
                    }
                }
        except Exception:
            pass

    try:
        results = collection.query(**query_params)
    except Exception as ex:
        raise HTTPException(
            status_code=500,
            detail=f"Chroma query failed: {ex}"
        )

    if not results or not results.get("ids"):
        return JSONResponse({"results": []})

    merged = {}

    for query_idx in range(len(results["ids"])):
        ids = results["ids"][query_idx]
        metas = results["metadatas"][query_idx]
        dists = results["distances"][query_idx]

        for idx, _id in enumerate(ids):
            meta = metas[idx]
            dist = float(dists[idx])

            if dist > threshold:
                continue

            page_id = meta.get("page_image_id") or _id

            if page_id not in merged:
                merged[page_id] = {
                    "id": _id,
                    "manga_id": meta.get("manga_id"),
                    "chapter_id": meta.get("chapter_id"),
                    "page_image_id": meta.get("page_image_id"),
                    "distance": dist,
                    "hits": 1,
                    "metadata": meta
                }
            else:
                merged[page_id]["hits"] += 1

                if dist < merged[page_id]["distance"]:
                    merged[page_id]["distance"] = dist
                    merged[page_id]["id"] = _id
                    merged[page_id]["metadata"] = meta

    final_results = sorted(
        merged.values(),
        key=lambda x: (
            x["distance"],
            -x["hits"]
        )
    )

    return JSONResponse({
        "results": final_results[:n_results]
    })


@app.get("/tts/languages")
async def get_languages():
    return {
        "success": True,
        "languages": [
            "ja",
            "en",
            "vi"
        ]
    }


@app.post("/tts")
async def text_to_speech(
    text: str = Form(...),
    language: str = Form("vi"),
    bg: BackgroundTasks = None
):
    filename = f"{uuid.uuid4()}.mp3"
    tts = gTTS(text=text, lang=language)
    tts.save(filename)

    if bg is not None:
        bg.add_task(os.remove, filename)

    return FileResponse(filename, media_type="audio/mpeg")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("ai.server:app", host="127.0.0.1", port=8000, reload=False)