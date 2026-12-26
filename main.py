# import os
# import io
# from PIL import Image
# from sentence_transformers import SentenceTransformer
# import chromadb
#
# # 1. Cấu hình đường dẫn
# DATA_FOLDER = "data"
# DB_FOLDER = "manga_db"
#
# # 2. Khởi tạo Model AI (Lần đầu chạy sẽ hơi lâu vì nó tải model về máy)
# print("--- Đang khởi động AI ---")
# model = SentenceTransformer('clip-ViT-B-32')
#
# # 3. Khởi tạo Database lưu trữ vĩnh viễn trên ổ cứng
# client = chromadb.PersistentClient(path=DB_FOLDER)
# collection = client.get_or_create_collection(name="manga_collection")
#
#
# def index_manga():
#     """Hàm này quét thư mục data và nạp vào AI"""
#     if not os.path.exists(DATA_FOLDER):
#         os.makedirs(DATA_FOLDER)
#         print(f"Hãy bỏ ảnh vào thư mục '{DATA_FOLDER}'")
#         return
#
#     # Lấy danh sách file trong máy
#     existing_ids = collection.get()['ids']
#     file_list = [f for f in os.listdir(DATA_FOLDER) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
#
#     new_files = [f for f in file_list if f not in existing_ids]
#
#     if not new_files:
#         print("Không có ảnh mới nào cần học.")
#         return
#
#     print(f"Đang học {len(new_files)} ảnh mới...")
#     for filename in new_files:
#         path = os.path.join(DATA_FOLDER, filename)
#         try:
#             img = Image.open(path).convert("RGB")
#             embedding = model.encode(img).tolist()
#
#             collection.add(
#                 ids=[filename],
#                 embeddings=[embedding],
#                 metadatas=[{"path": path}]
#             )
#             print(f"Đã nạp: {filename}")
#         except Exception as e:
#             print(f"Lỗi file {filename}: {e}")
#     print("--- Hoàn tất cập nhật dữ liệu! ---")
#
#
# def search_manga(image_path):
#     """Hàm tìm kiếm trang truyện từ một đường dẫn ảnh"""
#     if not os.path.exists(image_path):
#         print("Không tìm thấy file ảnh để tìm kiếm!")
#         return
#
#     query_img = Image.open(image_path).convert("RGB")
#     query_emb = model.encode(query_img).tolist()
#
#     results = collection.query(query_embeddings=[query_emb], n_results=1)
#
#     if results['ids'][0]:
#         res_id = results['ids'][0][0]
#         dist = results['distances'][0][0]
#         # Độ khớp: Khoảng cách càng nhỏ (gần 0) thì càng giống
#         print(f"\n[!] KẾT QUẢ: {res_id}")
#         print(f"[!] Độ khớp: {100 - (dist * 100):.2f}%")
#
#         # Mở ảnh gốc lên để xem
#         match_path = results['metadatas'][0][0]['path']
#         Image.open(match_path).show()
#     else:
#         print("Không tìm thấy kết quả nào.")
#
#
# # --- CHƯƠNG TRÌNH CHÍNH ---
# import tkinter as tk
# from tkinter import filedialog
#
#
# def select_file_and_search():
#     # Khởi tạo cửa sổ ẩn của tkinter
#     root = tk.Tk()
#     root.withdraw()
#     root.attributes("-topmost", True)  # Đưa cửa sổ lên trên cùng
#
#     print("\n[ Đang mở cửa sổ chọn ảnh... ]")
#     # Hiện bảng chọn file
#     file_path = filedialog.askopenfilename(
#         title="Chọn ảnh truyện cần tìm",
#         filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp")]
#     )
#
#     if file_path:
#         search_manga(file_path)
#     else:
#         print("Bạn chưa chọn ảnh nào.")
#
#
# # --- CHƯƠNG TRÌNH CHÍNH ---
# if __name__ == "__main__":
#     index_manga()
#
#     while True:
#         select_file_and_search()
#         tiep_tuc = input("\nBạn có muốn tìm ảnh khác không? (c/k): ")
#         if tiep_tuc.lower() != 'c':
#             break

import easyocr

if __name__ == "__main__":
    reader = easyocr.Reader(['ja', 'en'], gpu=False)
    print("OK")