import os
import json
import aiohttp
import requests
import asyncio
import sys
import signal
import re
from urllib.parse import urlparse
from playwright.async_api import async_playwright
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Environment variables
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_SEARCH_ENGINE_ID = os.getenv("GOOGLE_CX")
REDDIT_API_KEY = os.getenv("REDDIT_API_KEY")
STACKEXCHANGE_API_KEY = os.getenv("STACKEXCHANGE_API_KEY")

# Constants
PAGE_SEMAPHORE = asyncio.Semaphore(10)
SE_SPECIAL = {
    "stackoverflow.com": "stackoverflow", "serverfault.com": "serverfault",
    "superuser.com": "superuser", "askubuntu.com": "askubuntu",
    "mathoverflow.net": "mathoverflow", "stackapps.com": "stackapps",
}
_SENT_BOUNDARY = re.compile(r"([.!?])(?:[\"')\]]+)?\s+(?=[A-Z0-9\"(\[])", re.VERBOSE)

# Global state
_http_session = None
shutdown_flag = False

def setup_signal_handlers():
    """Setup signal handlers for graceful shutdown"""
    def signal_handler(signum, frame):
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

def split_sentences(text: str) -> list[str]:
    """Split text into sentences with length limits"""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    
    parts = []
    start = 0
    for m in _SENT_BOUNDARY.finditer(text):
        sentence = text[start:m.end()].strip()
        if len(sentence) > 3 and not sentence.endswith(('Mr.', 'Mrs.', 'Dr.', 'vs.', 'etc.', 'e.g.', 'i.e.')):
            parts.append(sentence[:1500] + "..." if len(sentence) > 1500 else sentence)
        start = m.end()

    # Handle remaining text
    if start < len(text):
        last_part = text[start:].strip()
        if len(last_part) > 3:
            parts.append(last_part[:1500] + "..." if len(last_part) > 1500 else last_part)
    
    return parts

def load_questions(file_path):
    """Load questions from JSONL file"""
    questions = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                questions.append({
                    "question": data.get("question", "").strip(),
                    "answer": data.get("answer", "").strip()
                })
    return questions

def load_processed(output_file):
    """Load already processed questions"""
    if not os.path.exists(output_file):
        return set()
    
    processed = set()
    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                processed.add(data.get('query', ''))
    return processed

def save_results_batch(results, output_file):
    """Save multiple results at once"""
    with open(output_file, 'a', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

def search_google(query: str):
    """Search Google and return results"""
    response = requests.get(
        "https://www.googleapis.com/customsearch/v1",
        params={"q": query, "key": GOOGLE_API_KEY, "cx": GOOGLE_SEARCH_ENGINE_ID},
        timeout=20,
    )
    response.raise_for_status()
    search_items = response.json().get("items") or []
    return [{"title": item["title"], "url": item["link"]} for item in search_items]

# URL parsing helpers
def get_reddit_post_id(url):
    match = re.search(r"(?:redd\.it/|/comments/)([a-z0-9]{5,8})", url, re.I)
    return match.group(1) if match else None

def get_se_site_param(host):
    return (host.split(".")[0] if host.endswith(".stackexchange.com") 
            else SE_SPECIAL.get(host.lower()))

def get_se_post_info(path):
    if match := re.match(r"/a/(\d+)", path):
        return "answer", match.group(1)
    if match := re.match(r"/(?:questions|q)/(\d+)", path):
        return "question", match.group(1)
    return None, None

async def fetch_reddit(post_url: str, limit: int = 200) -> str:
    """Fetch Reddit comments"""
    pid = get_reddit_post_id(post_url)
    if not pid: 
        return ""
    
    url = f"https://www.reddit.com/comments/{pid}.json?limit={limit}&raw_json=1"
    headers = {"User-Agent": "CommentFetcher/1.0"}
    
    session = await get_http_session()
    async with session.get(url, headers=headers, timeout=30) as r:
        r.raise_for_status()
        data = await r.json()

    comments = []
    def extract_comments(node):
        for child in node.get("data", {}).get("children", []):
            if child.get("kind") == "t1":
                comment_data = child["data"]
                if body := comment_data.get("body"):
                    comments.append(body)
                if isinstance(comment_data.get("replies"), dict):
                    extract_comments(comment_data["replies"])
    
    if isinstance(data, list) and len(data) > 1:
        extract_comments(data[1])
    
    return "\n".join(comments)

async def fetch_stackexchange(post_url: str, pagesize: int = 100) -> str:
    """Fetch StackExchange comments"""
    parsed = urlparse(post_url)
    site = get_se_site_param(parsed.netloc)
    if not site:
        return ""
    
    post_type, post_id = get_se_post_info(parsed.path)
    if not post_id:
        return ""

    endpoint = f"/{'answers' if post_type=='answer' else 'questions'}/{post_id}/comments"
    params = {
        "order": "desc", "sort": "creation", "site": site, 
        "filter": "withbody", "pagesize": pagesize
    }
    if STACKEXCHANGE_API_KEY:
        params["key"] = STACKEXCHANGE_API_KEY

    session = await get_http_session()
    url = f"https://api.stackexchange.com/2.3{endpoint}"
    async with session.get(url, params=params, timeout=30) as r:
        r.raise_for_status()
        data = await r.json()

    comments = [
        comment.get("body_markdown") or comment.get("body", "")
        for comment in data.get("items", [])
        if comment.get("body_markdown") or comment.get("body")
    ]
    
    return "\n".join(comments)

async def fetch_page_text_only(context, url: str): 
    """Fetch text content from a web page"""
    try:
        if url.startswith("https://www.reddit.com/"):
            text = await fetch_reddit(url)
        elif get_se_site_param(urlparse(url).netloc):
            text = await fetch_stackexchange(url)
        else:
            async with PAGE_SEMAPHORE:
                page = await context.new_page()
                try:
                    await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                    text = await page.evaluate("""
                        () => {
                            let content = document.querySelector('main, article, [role="main"], .content, .post, .entry') || document.body;
                            return (content.innerText || content.textContent || '').replace(/\\s+/g, ' ').trim();
                        }
                    """)
                finally:
                    await page.close()
        
        return text if text and len(text.strip()) > 100 else f"||| Could not extract meaningful content from {url}, text too short."

    except Exception as e:
        return f"Error: {str(e)}"

def create_error_result(question: str, answer: str, error: str, **kwargs):
    """Create standardized error result"""
    return {
        "query": question, 
        "answer": answer, 
        "total_results": 0, 
        "results": [],
        "error": error,
        **kwargs
    }

async def process_question(question_data, context, pbar):
    """Process a single question"""
    question = question_data['question']
    answer = question_data['answer']
    
    pbar.set_description(f"Searching: {question[:50]}...")
    
    try:
        return await asyncio.wait_for(
            get_search_results_text(question, answer, context),
            timeout=60.0
        )
    except asyncio.TimeoutError:
        print(f"TIMEOUT: Question exceeded 60s limit: '{question[:60]}...'")
        return create_error_result(
            question, answer, 
            "MAIN_TIMEOUT: Question processing exceeded 60 seconds",
            timeout_occurred=True, 
            timestamp=asyncio.get_event_loop().time()
        )
    except Exception as e:
        return create_error_result(
            question, answer,
            f"EXCEPTION: {str(e)}", 
            exception_occurred=True
        )

async def get_search_results_text(query: str, answer: str, context=None):
    """Get search results and extract text"""
    search_results = search_google(query)[:5]
    if not search_results:
        return {"query": query, "answer": answer, "total_results": 0, "results": []}
    
    async def scrape_single_page(result):
        page_text = await fetch_page_text_only(context, result['url'])
        return split_sentences(page_text)
    
    tasks = [scrape_single_page(result) for result in search_results]
    
    texts = await asyncio.gather(*tasks, return_exceptions=True)
    
    processed_texts = []
    for i, text in enumerate(texts):
        if isinstance(text, Exception):
            processed_texts.append([f"Error: {str(text)}"])
        else:
            processed_texts.append(text)
    
    if len(search_results) != 5:
        print(f"Warning: found {len(search_results)} results (expected 5) for: {query}")

    return {"query": query, "answer": answer, "total_results": len(search_results), "results": processed_texts}

async def process_batch(questions_data, output_file):
    """Process questions in batches"""
    global shutdown_flag
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        results_batch = []
        
        try:
            with tqdm(total=len(questions_data), desc="Processing questions", unit="q") as pbar:
                for i, question_data in enumerate(questions_data, 1):
                    if shutdown_flag:
                        print("\nShutdown requested. Saving current batch and exiting...")
                        break
                        
                    context = await browser.new_context()
                    try:
                        result = await process_question(question_data, context, pbar)
                        results_batch.append(result)
                        pbar.update(1)
                    finally:
                        await context.close()
                    
                    # Save batch every 10 items or at end
                    if i % 10 == 0 or i == len(questions_data) or shutdown_flag:
                        if results_batch:  # Only save if we have results
                            save_results_batch(results_batch, output_file)
                            results_batch = []
        finally:
            await browser.close()

async def main():
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print("Usage: python3.12 scrape.py input.jsonl output.jsonl [max_questions]")
        return
    
    setup_signal_handlers()
    
    input_file, output_file = sys.argv[1], sys.argv[2]
    max_questions = int(sys.argv[3]) if len(sys.argv) == 4 else None
    
    all_questions_data = load_questions(input_file)[:max_questions]
    processed = load_processed(output_file)
    remaining_data = [item for item in all_questions_data if item['question'] not in processed]
    
    print(f"Loaded {len(all_questions_data)} questions, {len(processed)} already processed")
    print(f"Processing {len(remaining_data)} remaining questions")
    
    try:
        if remaining_data:
            await process_batch(remaining_data, output_file)
            print(f"Results saved to {output_file}")
    finally:
        global _http_session
        if _http_session:
            await _http_session.close()

if __name__ == "__main__":
    asyncio.run(main())