import os
import json
import aiohttp
import requests
import asyncio
import sys
import signal
from playwright.async_api import async_playwright
from dotenv import load_dotenv
import re
from sentence_transformers import CrossEncoder
import torch
from itertools import islice
from urllib.parse import urlparse
from tqdm import tqdm
from primary_filter import rank

'''
========= How to Use =========

    python3.12 main.py in/in50k.jsonl ../out/out50k.jsonl 50000

==============================

'''

load_dotenv()

_http_session = None

PAGE_SEMAPHORE = asyncio.Semaphore(10)

shutdown_flag = False

def signal_handler(signum, frame):
    """Handle graceful shutdown on SIGINT/SIGTERM"""
    global shutdown_flag
    print(f"\nReceived signal {signum}. Initiating graceful shutdown...")
    shutdown_flag = True

signal.signal(signal.SIGINT, signal_handler)
if hasattr(signal, 'SIGTERM'):
    signal.signal(signal.SIGTERM, signal_handler)

async def get_http_session():
    global _http_session
    if _http_session is None:
        connector = aiohttp.TCPConnector(limit=100, limit_per_host=10)
        _http_session = aiohttp.ClientSession(
            connector=connector,
            cookie_jar=aiohttp.DummyCookieJar(),
            timeout=aiohttp.ClientTimeout(total=30)
        )
    return _http_session

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_SEARCH_ENGINE_ID = os.getenv("GOOGLE_CX")
REDDIT_API_KEY = os.getenv("REDDIT_API_KEY")
STACKEXCHANGE_API_KEY = os.getenv("STACKEXCHANGE_API_KEY")

# Model Stuff
def init_minilm(model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(model_name, device=device, max_length=512)
    return model

def batched(itin, n):
    it = iter(itin)
    while True:
        chunk = list(islice(it, n)) # next n
        if not chunk:
            return
        yield chunk

model = init_minilm()

def rank_sentences(query: str, sentences: list[str], model: CrossEncoder = model, top_k: int = 5, batch_size: int = 25, max_sentences: int = 25): 
    if not sentences:
        return ""
    sentences = rank(sentences, query, max_sentences) # uses slightly smarter cutoff
    
    pairs = [(query, s) for s in sentences]
    scores = []
    with torch.no_grad():
        for chunk in batched(pairs, batch_size):
            scores.extend(model.predict(chunk).tolist())
    ranked = sorted(zip(sentences, scores), key=lambda x: x[1], reverse=True)
    return "\n\n".join([s for s, _ in ranked[:top_k]]) # use delimiter "\n\n"


# ============= Sentence splitting ===============
_SENT_BOUNDARY = re.compile(
    r"""
    ([.!?])                # sentence end punctuation
    (?:["')\]]+)?          # optional closing quotes/brackets
    \s+                    # whitespace after
    (?=[A-Z0-9"(\[])       # next sentence starts with capital/number/quote/bracket
    """,
    re.VERBOSE,
)

def split_sentences(text: str) -> list[str]: # hopefully hard coding sentence splitting is ok... surely...
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = []
    start = 0
    for m in _SENT_BOUNDARY.finditer(text):
        end = m.end()
        sentence = text[start:end].strip()
        if len(sentence) > 3 and not sentence.endswith(('Mr.', 'Mrs.', 'Dr.', 'vs.', 'etc.', 'e.g.', 'i.e.')):
            if len(sentence) > 1500:
                sentence = sentence[:1500] + "..."
            parts.append(sentence)
        start = end
    last_part = text[start:].strip()
    if len(last_part) > 3:
        if len(last_part) > 1500:
            last_part = last_part[:1500] + "..."
        parts.append(last_part)
    
    return parts

# =================================================

def load_questions(file_path):
    questions = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                question = data.get("prompt") or data.get("question_text") or data.get("question") or ""
                if question.strip():
                    questions.append(question.strip())
    return questions


def load_processed(output_file):
    processed = set()
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    processed.add(data.get('query', ''))
    return processed


def save_result(result, output_file):
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False) + '\n')


def search_google(query: str):
    response = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={
            "q": query,
            "key": GOOGLE_API_KEY,
            "cx": GOOGLE_SEARCH_ENGINE_ID,
        },
        timeout=20,
    )
    response.raise_for_status()
    search_items = response.json().get("items") or []
    return [{"title": item["title"], "url": item["link"]} for item in search_items]


SE_SPECIAL = {
    "stackoverflow.com": "stackoverflow",
    "serverfault.com": "serverfault",
    "superuser.com": "superuser",
    "askubuntu.com": "askubuntu",
    "mathoverflow.net": "mathoverflow",
    "stackapps.com": "stackapps",
}

reddit_post_id = lambda url: (m := re.search(r"(?:redd\.it/|/comments/)([a-z0-9]{5,8})", url, re.I)) and m.group(1)
se_site_param = lambda host: (host.split(".")[0] if host.endswith(".stackexchange.com") else SE_SPECIAL.get(host.lower()))
se_post = lambda path: ("answer", m.group(1)) if (m := re.match(r"/a/(\d+)", path)) else (("question", m.group(1)) if (m := re.match(r"/(?:questions|q)/(\d+)", path)) else (None, None))

async def fetch_reddit(post_url: str, limit: int = 200) -> str:
    pid = reddit_post_id(post_url)
    if not pid: return ""
    url = f"https://www.reddit.com/comments/{pid}.json?limit={limit}&raw_json=1"
    headers = {"User-Agent": "CommentFetcher/1.0"}
    
    session = await get_http_session()
    async with session.get(url, headers=headers, timeout=30) as r:
        r.raise_for_status()
        data = await r.json()

    out = []
    def walk(node):
        for c in node.get("data", {}).get("children", []):
            if c.get("kind") == "t1":
                d = c["data"]
                out.append({
                    "id": d.get("id"),
                    "author": d.get("author"),
                    "body": d.get("body"),
                    "score": d.get("score"),
                    "created_utc": d.get("created_utc"),
                    "parent_id": d.get("parent_id"),
                    "permalink": "https://www.reddit.com" + d.get("permalink",""),
                })
                if isinstance(d.get("replies"), dict): walk(d["replies"])
    if isinstance(data, list) and len(data) > 1: walk(data[1])
    return "\n".join(o.get("body", "") for o in out if o.get("body"))


async def fetch_stackexchange(post_url: str, pagesize: int = 100) -> str:
    p = urlparse(post_url)
    site = se_site_param(p.netloc)
    if not site: return ""
    ptype, pid = se_post(p.path)
    if not pid: return ""

    base = "https://api.stackexchange.com/2.3"
    endpoint = f"/{'answers' if ptype=='answer' else 'questions'}/{pid}/comments"
    params = {"order":"desc","sort":"creation","site":site,"filter":"withbody","pagesize":pagesize}
    if STACKEXCHANGE_API_KEY: params["key"] = STACKEXCHANGE_API_KEY

    session = await get_http_session()
    async with session.get(base+endpoint, params=params, timeout=30) as r:
        r.raise_for_status()
        data = await r.json()

    comments = [{
        "id": str(c.get("comment_id")),
        "author": (c.get("owner") or {}).get("display_name"),
        "body": c.get("body_markdown") or c.get("body"),
        "score": c.get("score"),
        "creation_date": c.get("creation_date"),
        "post_type": ptype,
        "post_id": pid,
    } for c in data.get("items", [])]
    
    return "\n".join(c.get("body", "") for c in comments if c.get("body"))

async def fetch_page_text_only(query, context, url: str): 
    try:
        if url.startswith("https://www.reddit.com/"):
            text = await fetch_reddit(url)
        elif se_site_param(urlparse(url).netloc):
            text = await fetch_stackexchange(url)
        else:
            async with PAGE_SEMAPHORE:
                page = None
                try:
                    page = await context.new_page()
                    await page.goto(url, wait_until="domcontentloaded", timeout=5000)
                    text = await page.evaluate("""
                    () => {
                        let content = document.querySelector('main, article, [role="main"], .content, .post, .entry');
                        if (!content) {
                            content = document.body;
                        }
                        let text = content.innerText || content.textContent || '';
                        
                        text = text.replace(/\\s+/g, ' ').trim();

                        return text;
                    }
                """)
                except Exception as page_error:
                    if page:
                        try:
                            await page.close()
                        except:
                            pass  
                    raise page_error
                finally:
                    if page:
                        try:
                            await page.close()
                        except:
                            pass  
        
        if text and len(text.strip()) > 100:
            return text
        else:
            return f"||| Could not extract meaningful content from {url}, text too short."

    except Exception as e:
        return f"Error: {str(e)}"


async def rank_text_async(query: str, text: str):
    if not text or text.startswith("|||") or text.startswith("Error:"):
        return text
    
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, rank_sentences, query, split_sentences(text))


async def process_batch(questions, output_file):
    global shutdown_flag
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        
        try:
            results_batch = []
            
            with tqdm(total=len(questions), desc="Processing questions", unit="q") as pbar:
                for i, question in enumerate(questions, 1):
                    # Check for shutdown signal
                    if shutdown_flag:
                        print("\nShutdown requested. Saving current batch and exiting...")
                        break
                        
                    context = None
                    try:
                        context = await browser.new_context()
                        pbar.set_description(f"Searching: {question[:50]}...")
                        
                        try:
                            result = await asyncio.wait_for(
                                get_search_results_text(question, context),
                                timeout=60.0  # 1 minute max per question
                            )
                            results_batch.append(result)
                        except asyncio.TimeoutError:
                            timeout_result = {
                                "query": question,
                                "total_results": 0,
                                "results": [],
                                "error": "MAIN_TIMEOUT: Question processing exceeded 120 seconds",
                                "timeout_occurred": True,
                                "timestamp": asyncio.get_event_loop().time()
                            }
                            results_batch.append(timeout_result)
                            pbar.set_description(f"TIMEOUT: {question[:30]}...")
                            print(f"TIMEOUT: Question {i} exceeded 60s limit: '{question[:60]}...'")

                        pbar.update(1)
                        
                    except Exception as e:
                        pbar.set_description(f"Error: {question[:30]}...")
                        error_result = {
                            "query": question, 
                            "total_results": 0, 
                            "results": [], 
                            "error": f"EXCEPTION: {str(e)}",
                            "exception_occurred": True
                        }
                        results_batch.append(error_result)
                        pbar.update(1)
                        print(f"Error processing question '{question[:50]}...': {str(e)}")
                    finally:
                        if context:
                            try:
                                await context.close()
                            except Exception as close_error:
                                print(f"Error closing context: {str(close_error)}")
                    
                    if i % 10 == 0 or i == len(questions) or shutdown_flag:
                        for result in results_batch:
                            save_result(result, output_file)
                        results_batch = []  # Clear the batch
        finally:
            try:
                await browser.close()
            except Exception as browser_close_error:
                print(f"Error closing browser: {str(browser_close_error)}")


async def get_search_results_text(query: str, context=None):
    search_results = search_google(query)
    if not search_results:
        print("Error occurred when searching Google: no/None search results")
        return {"query": query, "total_results": 0, "results": []}

    if not context:
        raise ValueError("Context must be provided to get_search_results_text")
    
    try:
        text_tasks = [
            fetch_page_text_only(query, context, result['url'])
            for result in search_results[:10]
        ]
        raw_texts = await asyncio.wait_for(
            asyncio.gather(*text_tasks, return_exceptions=True), 
            timeout=60.0
        )
        
        ranking_tasks = [
            rank_text_async(query, text if not isinstance(text, Exception) else f"Error: {str(text)}")
            for text in raw_texts
        ]
        ranked_texts = await asyncio.wait_for(
            asyncio.gather(*ranking_tasks, return_exceptions=True),
            timeout=30.0 
        )
        
        results = []
        for i, (result, text) in enumerate(zip(search_results[:10], ranked_texts), 1):
            if isinstance(text, Exception):
                text = f"Error: {str(text)}"
            
            results.append({
                "rank": i,
                "title": result['title'],
                "url": result['url'],
                "text": text if text and not text.startswith("|||") else "" # sentinal value detection
            })
        
        return {
            "query": query,
            "total_results": len(results),
            "results": results
        }
    except asyncio.TimeoutError:
        print(f"Timeout occurred while processing query: {query[:50]}...")
        return {
            "query": query,
            "total_results": 0,
            "results": [],
            "error": "Timeout occurred"
        }
    except Exception as e:
        # Log the error but don't close the context here since it's managed by caller
        print(f"Error in get_search_results_text: {str(e)}")
        return {
            "query": query,
            "total_results": 0,
            "results": [],
            "error": str(e)
        }

async def main():
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print("python3.12 mvp.py input.jsonl output.jsonl [max_questions]")
        return
    
    input_file, output_file = sys.argv[1], sys.argv[2]
    max_questions = int(sys.argv[3]) if len(sys.argv) == 4 else None
    
    all_questions = load_questions(input_file)
    
    if max_questions:
        all_questions = all_questions[:max_questions]
    
    processed = load_processed(output_file)
    remaining = [q for q in all_questions if q not in processed]
    
    print(f"Loaded {len(all_questions)} questions, {len(processed)} already processed")
    print(f"Processing {len(remaining)} remaining questions")
    
    try:
        if remaining:
            await process_batch(remaining, output_file)
            print(f"Results saved to {output_file}")
        else:
            print("No remaining questions to process.")
    finally:
        # Clean up the shared HTTP session
        global _http_session
        if _http_session:
            await _http_session.close()

if __name__ == "__main__":
    asyncio.run(main())
