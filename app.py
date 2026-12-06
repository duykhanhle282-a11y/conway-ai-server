import json
import os
from typing import Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from groq import Groq

app = FastAPI(title="Godot AI Bridge")
key = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=key) if key else None
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

class Command(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)

SYSTEM_PROMPT = '''
Bạn là AI điều phối nhân viên văn phòng 3D Godot. Trả về duy nhất JSON object:
{"reply":"câu trả lời tiếng Việt","move_target":"tên nhân viên/all/chuỗi rỗng","action":"move hoặc none","employee_status":"working hoặc idle","task":"mô tả ngắn"}
Chỉ action=move khi user yêu cầu di chuyển/tập hợp nhân viên. Không giả vờ đã thực hiện tác vụ ngoài đời. Không tạo mã Python/shell để server thực thi. Nếu không cần di chuyển thì move_target="" và action="none".
'''

@app.get("/")
def root():
    return {"service":"Godot AI bridge","status":"online"}

@app.get("/health")
def health():
    return {"status":"ok","provider":"groq" if client else "not_configured","model":MODEL,"execution":"disabled"}

@app.post("/command")
def execute_command(cmd: Command):
    if client is None:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY chưa được cấu hình trên Render.")
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":cmd.prompt}],
            response_format={"type":"json_object"},
            temperature=0.2,
            max_tokens=500,
        )
        parsed: Any = json.loads(completion.choices[0].message.content or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("AI output must be JSON object")
        reply = str(parsed.get("reply","Đã nhận lệnh."))[:1500]
        target = str(parsed.get("move_target",""))[:100]
        action = parsed.get("action","none")
        if action not in ("move","none") or (action == "move" and not target):
            action = "none"
        data = {"reply":reply,"move_target":target,"action":action,
                "employee_status":"working" if action == "move" else "idle",
                "task":str(parsed.get("task",""))[:300]}
        # Matches Godot parser: parse response["data"] as JSON string.
        return {"status":"success","data":json.dumps(data,ensure_ascii=False),
                "reply":reply,"move_target":target,"action":action}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail="AI provider error; kiểm tra Render logs.") from exc
