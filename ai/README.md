FastAPI AI service

Endpoints:
- POST /index
  - multipart form: file (image), manga_id, chapter_id, page_image_id
  - returns JSON {"status":"ok","id":safe_id}

- POST /search
  - multipart form: file (image), allowed_ids (optional, JSON array string), n_results (int), threshold (float)
  - returns JSON {"results": [{id,manga_id,chapter_id,page_image_id,distance,metadata}, ...]}

Run locally (from project root):

```powershell
# activate your venv if not already
.\.venv\Scripts\activate
# start server
python -m ai.server
# or
uvicorn ai.server:app --host 127.0.0.1 --port 8000
```

Example C# call (HttpClient):
```csharp
using var client = new HttpClient();
using var content = new MultipartFormDataContent();
content.Add(new StreamContent(File.OpenRead(localImagePath)), "file", Path.GetFileName(localImagePath));
content.Add(new StringContent(mangaId), "manga_id");
content.Add(new StringContent(chapterId), "chapter_id");
content.Add(new StringContent(pageImageId), "page_image_id");
var res = await client.PostAsync("http://127.0.0.1:8000/index", content);
```

