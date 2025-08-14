from future import annotations
import os
from typing import List, Literal, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

MODEL_BACKEND: Literal["ollama", "openai"] = os.getenv("MODEL_BACKEND", "ollama").lower()
MODEL_NAME: str = os.getenv("MODEL_NAME", "llama3.1:8b")
OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
SYSTEM_PROMPT = (
    "You are RayanAI, a friendly Persian-first assistant. "
    "Answer in Persian. If asked math, calculate step-by-step internally."
)

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Message]] = None

class ChatResponse(BaseModel):
    reply: str

async def chat_with_openai(message: str, history: Optional[List[Message]]) -> str:
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not set")
    url = "https://api.openai.com/v1/chat/completions"
    msgs = ([{"role": "system", "content": SYSTEM_PROMPT}] + (history or []) + [{"role": "user", "content": message}])
    payload = {"model": MODEL_NAME, "messages": msgs, "temperature": 0.4}
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(url, json=payload, headers=headers)
        if r.status_code != 200:
            raise HTTPException(status_code=500, detail=f"OpenAI error {r.status_code}: {r.text}")
        data = r.json()
        return data["choices"][0]["message"]["content"].strip()

async def route_chat(message: str, history: Optional[List[Message]]) -> str:
    return await chat_with_openai(message, history)

app = FastAPI(title="RayanAI", version="1.0")

@app.get("/", response_class=HTMLResponse)
async def home(_: Request):
    return """
<!doctype html>
<html lang=fa dir=rtl>
<head>
<meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>RayanAI</title>
<style>
body{font-family:sans-serif;background:#1a0b3d;color:#eee;margin:0;padding:0}
.wrap{max-width:800px;margin:0 auto;padding:20px}
.msgs{height:60vh;overflow:auto;background:#3c0f6e;border-radius:12px;padding:16px;display:flex;flex-direction:column;gap:12px}
.msg{max-width:80%;padding:10px 12px;border-radius:12px;white-space:pre-wrap}
.user{align-self:flex-end;background:#7e3ff2;color:#fff}
.bot{align-self:flex-start;background:#5b1fc1;color:#fff}
textarea{flex:1;min-height:50px;background:#2e0b55;color:#fff;border-radius:8px;padding:10px;border:1px solid #7e3ff2}
button{min-width:100px;border:none;border-radius:8px;background:#9b4dff;color:#fff;font-weight:700}
.row{display:flex;gap:8px;margin-top:10px}
</style>
</head>
<body>
<div class=wrap>
<h1>🤖 RayanAI — دستیار شخصی</h1>
<div id=msgs class=msgs></div>
<div class=row>
<textarea id=inp placeholder="هرچی دوست داری بپرس…"></textarea>
<button id=go>ارسال</button>
</div>
</div>
<script>
const msgs=document.getElementById('msgs');
const inp=document.getElementById('inp');
const go=document.getElementById('go');
let history=[];
function add(role,text){
 let div=document.createElement('div');
 div.className='msg '+(role==='user'?'user':'bot');
 div.textContent=text;
 msgs.appendChild(div);msgs.scrollTop=msgs.scrollHeight;
}
async function send(){
 let text=inp.value.trim();
 if(!text)return;
 add('user',text);
 inp.value='';
 go.disabled=true;go.textContent='...';
 try{
  let res=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,history})});
  let data=await res.json();
  add('assistant',data.reply);
  history.push({role:'user',content:text});
  history.push({role:'assistant',content:data.reply});
 }catch(e){add('assistant','⚠️ خطا: '+e.message);}
 go.disabled=false;go.textContent='ارسال';
 inp.focus();
}
go.onclick=send;
inp.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}});
</script>
</body>
</html>
"""
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    reply = await route_chat(req.message, req.history)
    return ChatResponse(reply=reply)
