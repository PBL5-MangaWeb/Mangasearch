# import sys
# import json
# from PIL import Image
# from sentence_transformers import SentenceTransformer
# import chromadb
#
# # SAFE ARG CHECK
# if len(sys.argv) < 3:
#     allowed_ids = []
# else:
#     try:
#         allowed_ids = json.loads(sys.argv[2])
#     except Exception:
#         allowed_ids = []
#
# image_path = sys.argv[1]
#
# model = SentenceTransformer('clip-ViT-B-32')
#
# client = chromadb.PersistentClient(path="ai/manga_db")
#
# collection = client.get_or_create_collection(
#     name="manga_collection"
# )
#
# img = Image.open(image_path).convert("RGB")
#
# embedding = model.encode(img).tolist()
#
# query_params = {
#     "query_embeddings": [embedding],
#     "n_results": 5
# }
#
# # SAFE FILTER
# if allowed_ids:
#     query_params["where"] = {
#         "manga_id": {"$in": allowed_ids}
#     }
#
# results = collection.query(**query_params)
#
# if not results["ids"][0]:
#     print("")
#     sys.exit()
#
# best = results["metadatas"][0][0]
# distance = results["distances"][0][0]
#
# if distance > 0.35:
#     print("")
#     sys.exit()
#
# print(json.dumps({
#     "manga_id": best["manga_id"],
#     "chapter_id": best["chapter_id"],
#     "distance": distance
# }))
