import os
from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import subprocess

app = FastAPI()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

class Command(BaseModel):
    prompt: str

@app.post("/command")
def execute_command(cmd: Command):
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are Conway Automaton. Write ONLY raw Python code to accomplish the user's request. No markdown, no explanations. Use print() to output the result."},
            {"role": "user", "content": cmd.prompt}
        ],
        model="openai/gpt-oss-20b",
    )
    code = chat_completion.choices[0].message.content.strip()
    if code.startswith("```python"): code = code[9:]
    if code.endswith("```"): code = code[:-3]
    try:
        result = subprocess.run(["python", "-c", code], capture_output=True, text=True, timeout=10)
        return {"status": "success", "code_written": code, "output": result.stdout, "error": result.stderr}
    except Exception as e:
        return {"status": "error", "message": str(e)}
