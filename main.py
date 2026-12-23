import os
import urllib.parse
import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

app = FastAPI(title="Smart Fallback AI, Video & Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MY_API_KEY = os.getenv("MY_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY")

PROTO = "https" + "://"


def make_url(domain: str, *paths: str) -> str:
    clean_domain = domain.replace("https://", "").replace("http://", "").strip("/")
    clean_paths = "/".join(str(p).strip("/") for p in paths if p)
    return f"{PROTO}{clean_domain}/{clean_paths}" if clean_paths else f"{PROTO}{clean_domain}"


def format_openai_response(content: str, model_name: str = "custom-fallback"):
    return {
        "id": "chatcmpl-custom",
        "object": "chat.completion",
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


async def fetch_pollinations_video_bytes(prompt: str):
    if not POLLINATIONS_API_KEY:
        return None, "Ошибка: переменная POLLINATIONS_API_KEY не добавлена в Environment на Render."

    encoded = urllib.parse.quote(prompt)
    headers = {"Authorization": f"Bearer {POLLINATIONS_API_KEY}"}
    domain = "gen.pollinations.ai"

    try:
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            model_id = "bytedance/seedance-2.6"
            try:
                models_url = make_url(domain, "video", "models")
                models_resp = await client.get(models_url, headers=headers)
                if models_resp.status_code == 200:
                    models_data = models_resp.json()
                    items = models_data if isinstance(models_data, list) else models_data.get("data", [])
                    if items and isinstance(items[0], dict) and items[0].get("id"):
                        model_id = items[0]["id"]
            except Exception:
                pass

            video_url = make_url(domain, "video", encoded) + f"?model={urllib.parse.quote(model_id)}"
            resp = await client.get(video_url, headers=headers)
            if resp.status_code == 200 and len(resp.content) > 1000:
                return resp.content, None
            return None, f"Ошибка Pollinations (статус {resp.status_code}): {resp.text[:300]}"
    except Exception as e:
        return None, f"Сбой запроса видео: {str(e)}"


async def yandex_fallback_search(query: str) -> str:
    encoded_q = urllib.parse.quote(query)
    yandex_url = make_url("yandex.ru", f"search/?text={encoded_q}")
    screenshot_url = make_url("https://wordpress.com", "mshots", "v1", urllib.parse.quote(yandex_url, safe="")) + "?w=1000"

    result_blocks = [
        f"[![Посмотреть в Яндексе]({screenshot_url})]({yandex_url})\n",
        f"🔗 **[Открыть поиск в Яндексе: {query}]({yandex_url})**\n---",
    ]

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept-Language": "ru-RU,ru;q=0.9",
    }

    parsed_items = []
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        try:
            resp = await client.get(yandex_url, headers=headers)
            if resp.status_code == 200 and "SmartCaptcha" not in resp.text:
                soup = BeautifulSoup(resp.text, "html.parser")
                for item in soup.select("li.serp-item")[:5]:
                    title_el = item.select_one("h2")
                    link_el = item.select_one("a[href^='http']")
                    snippet_el = item.select_one(".OrganicTextContentSpan, .text-container")
                    if title_el and link_el:
                        title = title_el.get_text(strip=True)
                        href = link_el.get("href")
                        snippet = snippet_el.get_text(strip=True) if snippet_el else ""
                        parsed_items.append(f"### [{title}]({href})\n`{href}`\n{snippet}")
        except Exception:
            pass

        if not parsed_items:
            try:
                ddg_url = make_url("https://duckduckgo.com", f"html/?q={encoded_q}")
                resp = await client.get(ddg_url, headers=headers)
                soup = BeautifulSoup(resp.text, "html.parser")
                for res in soup.select(".result")[:5]:
                    title_el = res.select_one(".result__a")
                    snippet_el = res.select_one(".result__snippet")
                    if title_el:
                        title = title_el.get_text(strip=True)
                        href = title_el.get("href", yandex_url)
                        snippet = snippet_el.get_text(strip=True) if snippet_el else ""
                        parsed_items.append(f"### [{title}]({href})\n`{href}`\n{snippet}")
            except Exception:
                pass

    if parsed_items:
        result_blocks.extend(parsed_items)
    else:
        result_blocks.append("Нажми на скриншот выше, чтобы посмотреть полную выдачу в Яндексе.")

    return "\n\n".join(result_blocks)


async def run_ai_cascade(messages: list, custom_model: str = None):
    providers = []

    if OPENROUTER_API_KEY:
        providers.append({
            "name": "openrouter",
            "url": make_url("openrouter.ai", "api", "v1", "chat", "completions"),
            "key": OPENROUTER_API_KEY,
            "model": custom_model or "google/gemini-2.0-flash-exp:free",
        })

    if OPENAI_API_KEY:
        providers.append({
            "name": "openai",
            "url": make_url("https://openai.com", "v1", "chat", "completions"),
            "key": OPENAI_API_KEY,
            "model": "gpt-4o-mini",
        })

    if GEMINI_API_KEY:
        providers.append({
            "name": "gemini-free",
            "url": make_url("https://googleapis.com", "v1beta", "openai", "chat", "completions"),
            "key": GEMINI_API_KEY,
            "model": "gemini-2.5-flash",
        })

    async with httpx.AsyncClient(timeout=35.0) as client:
        for p in providers:
            try:
                payload = {
                    "model": p["model"],
                    "messages": messages,
                    "temperature": 0.7,
                }
                headers = {
                    "Authorization": f"Bearer {p['key']}",
                    "Content-Type": "application/json",
                }
                resp = await client.post(p["url"], json=payload, headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    if "choices" in data and len(data["choices"]) > 0:
                        return data
            except Exception:
                continue

    return None


@app.get("/")
def home():
    return {"status": "online"}


@app.get("/ask")
async def ask_browser(key: str, text: str):
    if not MY_API_KEY or key != MY_API_KEY:
        raise HTTPException(status_code=401, detail="Неверный API ключ")

    lower_msg = text.lower()

    if "видео" in lower_msg:
        clean_prompt = lower_msg.replace("видео", "").strip() or "A futuristic car driving fast along a highway"
        video_bytes, err = await fetch_pollinations_video_bytes(clean_prompt)
        if video_bytes:
            return Response(content=video_bytes, media_type="video/mp4")
        return {"error": err}

    if "нарисуй" in lower_msg:
        clean_prompt = lower_msg.replace("нарисуй", "").strip() or "beautiful art"
        encoded_prompt = urllib.parse.quote(clean_prompt)
        img_url = make_url("image.pollinations.ai", "prompt", encoded_prompt) + "?width=768&height=768&nologo=true"
        return {"image_url": img_url}

    ai_data = await run_ai_cascade([{"role": "user", "content": text}])
    if ai_data:
        return {"result": ai_data["choices"][0]["message"]["content"]}

    return {"result": await yandex_fallback_search(text)}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    if not MY_API_KEY:
        raise HTTPException(status_code=500, detail="MY_API_KEY не задан в Environment")

    auth_header = request.headers.get("Authorization")
    if not auth_header or auth_header != f"Bearer {MY_API_KEY}":
        raise HTTPException(status_code=401, detail="Неверный API ключ")

    body = await request.json()
    messages = body.get("messages", [])
    last_user_msg = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user_msg = str(m.get("content", ""))
            break

    lower_msg = last_user_msg.lower()

    if "видео" in lower_msg:
        clean_prompt = lower_msg.replace("видео", "").strip() or "A futuristic car driving fast along a highway"
        encoded_p = urllib.parse.quote(f"видео {clean_prompt}")
        host = str(request.base_url).rstrip("/")
        direct_mp4_link = f"{host}/ask?key={MY_API_KEY}&text={encoded_p}"
        return format_openai_response(f"🎬 [Открыть / скачать MP4 видео]({direct_mp4_link})", "pollinations-video")

    if "нарисуй" in lower_msg:
        clean_prompt = lower_msg.replace("нарисуй", "").strip() or "beautiful art"
        encoded_prompt = urllib.parse.quote(clean_prompt)
        image_url = make_url("image.pollinations.ai", "prompt", encoded_prompt) + "?width=768&height=768&nologo=true"
        md_reply = f"Вот твоё изображение по запросу «{clean_prompt}»:\n\n![{clean_prompt}]({image_url})"
        return format_openai_response(md_reply, "pollinations-free")

