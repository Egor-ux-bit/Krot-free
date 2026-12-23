import os
import asyncio
import urllib.parse
import httpx
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

app = FastAPI(title="Smart Fallback AI, Video & Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Все ключи читаются ТОЛЬКО из переменных окружения Render (Value)
MY_API_KEY = os.getenv("MY_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
POLLINATIONS_API_KEY = os.getenv("POLLINATIONS_API_KEY")
JSON2VIDEO_API_KEY = os.getenv("JSON2VIDEO_API_KEY")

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


def get_pollinations_image_url(prompt: str, seed: int = 1) -> str:
    encoded = urllib.parse.quote(prompt)
    base = make_url("image.pollinations.ai", "prompt", encoded)
    url = f"{base}?width=1280&height=720&nologo=true&seed={seed}"
    if POLLINATIONS_API_KEY:
        url += f"&key={urllib.parse.quote(POLLINATIONS_API_KEY)}"
    return url


async def generate_json2video_mp4(prompt: str):
    if not JSON2VIDEO_API_KEY:
        return None, "Ошибка: переменная JSON2VIDEO_API_KEY не добавлена в Environment на Render."

    # Создаём 3 динамических кадра по промпту для плавного видеоролика (9 секунд)
    img1 = get_pollinations_image_url(f"{prompt}, wide cinematic shot, establishing view", seed=101)
    img2 = get_pollinations_image_url(f"{prompt}, dynamic tracking action shot, motion blur", seed=202)
    img3 = get_pollinations_image_url(f"{prompt}, dramatic close up angle, golden hour lighting", seed=303)

    movie_payload = {
        "resolution": "hd",
        "quality": "high",
        "scenes": [
            {
                "duration": 3,
                "elements": [
                    {"type": "image", "src": img1, "zoom": 10}
                ],
            },
            {
                "duration": 3,
                "elements": [
                    {"type": "image", "src": img2, "zoom": -10}
                ],
            },
            {
                "duration": 3,
                "elements": [
                    {"type": "image", "src": img3, "zoom": 10}
                ],
            },
        ],
    }

    api_url = make_url("https://json2video.com", "v2", "movies")
    headers = {
        "x-api-key": JSON2VIDEO_API_KEY,
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # 1. Запускаем рендер видео
            create_resp = await client.post(api_url, json=movie_payload, headers=headers)
            if create_resp.status_code not in (200, 201):
                return None, f"Ошибка запуска JSON2Video (статус {create_resp.status_code}): {create_resp.text[:250]}"

            project_id = create_resp.json().get("project")
            if not project_id:
                return None, f"Не получен ID проекта JSON2Video: {create_resp.text[:250]}"

            # 2. Ждём готовности MP4 (обычно 10-25 секунд)
            status_url = f"{api_url}?project={project_id}"
            for _ in range(35):
                await asyncio.sleep(2.5)
                check_resp = await client.get(status_url, headers=headers)
                if check_resp.status_code == 200:
                    movie_info = check_resp.json().get("movie", {})
                    status = movie_info.get("status")
                    if status == "done" and movie_info.get("url"):
                        return movie_info["url"], None
                    if status == "error":
                        return None, f"Ошибка рендера JSON2Video: {movie_info.get('message', 'unknown error')}"

            return None, "Таймаут ожидания рендера JSON2Video. Попробуй обновить страницу."
    except Exception as e:
        return None, f"Сбой запроса JSON2Video: {str(e)}"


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
        video_url, err = await generate_json2video_mp4(clean_prompt)
        if video_url:
            # Сразу перенаправляем браузер на готовый MP4-файл, чтобы открылся плеер!
            return RedirectResponse(url=video_url)
        return {"error": err}

    if "нарисуй" in lower_msg:
        clean_prompt = lower_msg.replace("нарисуй", "").strip() or "beautiful art"
        return {"image_url": get_pollinations_image_url(clean_prompt, seed=42)}

