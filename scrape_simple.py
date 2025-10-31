import json
import asyncio
import sys
import signal
import os
from playwright.async_api import async_playwright
from tqdm import tqdm
import re

shutdown_flag = False

total_failures = 0

def signal_handler(signum, frame):
    global shutdown_flag
    print("\nGraceful shutdown requested...")
    shutdown_flag = True

signal.signal(signal.SIGINT, signal_handler)

def load_data_from_file(file_path):
    data_entries = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                try:
                    data = json.loads(line)
                    if 'links' in data and isinstance(data['links'], list):
                        data_entries.append({
                            'line_number': line_num,
                            'data': data
                        })
                    else:
                        print(f"Warning: No 'links' field or not a list in line {line_num}")
                        
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON on line {line_num}: {e}")
                    continue
    
    return data_entries

def load_processed_lines(output_file):
    processed_lines = set()
    if os.path.exists(output_file):
        with open(output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        if 'line_number' in data:
                            processed_lines.add(data['line_number'])
                    except json.JSONDecodeError:
                        continue
    return processed_lines

def save_result(result, output_file):
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result, ensure_ascii=False) + '\n')

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

async def scrape_url(url, page):
    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=10000)
        await page.wait_for_timeout(5000)
        text = await page.evaluate("""
        () => {
            // javascript makes me sad
            let content = document.querySelector('main, article, [role="main"], .content, .post, .entry');
            if (!content) {
                content = document.body;
            }
            let text = content.innerText || content.textContent || '';
            
            text = text.replace(/\\s+/g, ' ').trim();

            return text;
        }
        """)
        
        return clean_text(text)
        
    except Exception as e:
        return ""

async def scrape_url_with_context(url, browser):
    if not url:
        return ""
    
    context = await browser.new_context()
    try:
        page = await context.new_page()
        return await scrape_url(url, page)
    finally:
        await context.close()

async def process_entry(entry, browser):
    global shutdown_flag, total_failures
    
    if shutdown_flag:
        return None
        
    data = entry['data']
    links = data['links']
    
    if not links:
        result = data.copy()
        result['pages'] = []
        result['line_number'] = entry['line_number']
        del result['links']
        return result
    
    links_to_process = links[:5]
    
    try:
        if shutdown_flag:
            return None
            
        tasks = [scrape_url_with_context(url, browser) for url in links_to_process]
        
        pages = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=30.0
        )
        
        failed_count = 0
        processed_pages = []
        for page in pages:
            if isinstance(page, Exception) or not page:
                processed_pages.append("")
                failed_count += 1
            else:
                processed_pages.append(page)
        
        pages = processed_pages
        total_failures += failed_count
        
    except asyncio.TimeoutError:
        total_failures += len(links)
        pages = [""] * len(links)
    except Exception as e:
        total_failures += len(links)
        pages = [""] * len(links)
    
    result = data.copy()
    result['pages'] = pages
    result['line_number'] = entry['line_number']
    del result['links']
    
    return result


async def main():
    global shutdown_flag
    
    if len(sys.argv) < 3:
        print("Usage: python scrape_simple.py input.jsonl output.jsonl [max_entries]")
        return
    
    input_file, output_file = sys.argv[1], sys.argv[2]
    max_entries = int(sys.argv[3]) if len(sys.argv) > 3 else None

    print(f"Loading data from {input_file}...")
    all_entries = load_data_from_file(input_file)
    
    if max_entries:
        all_entries = all_entries[:max_entries]
    
    processed_lines = load_processed_lines(output_file)
    remaining_entries = [e for e in all_entries if e['line_number'] not in processed_lines]
    
    print(f"Total entries: {len(all_entries)}")
    print(f"Already processed: {len(processed_lines)}")
    print(f"Remaining to process: {len(remaining_entries)}")
    
    if not remaining_entries:
        print("No entries to process!")
        return
    
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            batch_size = 10
            
            with tqdm(total=len(remaining_entries), desc="Processing entries") as pbar:
                for i in range(0, len(remaining_entries), batch_size):
                    if shutdown_flag:
                        print("\nShutdown flag detected, stopping...")
                        break
                    
                    # Get batch of entries
                    batch = remaining_entries[i:i + batch_size]
                    
                    try:
                        tasks = [process_entry(entry, browser) for entry in batch]
                        results = await asyncio.gather(*tasks, return_exceptions=True)
                        
                        for entry, result in zip(batch, results):
                            if isinstance(result, Exception):
                                print(f"Error processing entry {entry['line_number']}: {str(result)}")
                                error_result = entry['data'].copy()
                                error_result['pages'] = []
                                error_result['line_number'] = entry['line_number']
                                if 'links' in error_result:
                                    del error_result['links']
                                save_result(error_result, output_file)
                            elif result:  # Only save if not interrupted
                                save_result(result, output_file)
                                num_links = len(entry['data'].get('links', []))
                                pbar.set_description(f"Batch: {num_links} links")
                            
                            pbar.update(1)
                            
                    except Exception as e:
                        print(f"Error processing batch: {str(e)}")
                        for entry in batch:
                            error_result = entry['data'].copy()
                            error_result['pages'] = []
                            error_result['line_number'] = entry['line_number']
                            if 'links' in error_result:
                                del error_result['links']
                            save_result(error_result, output_file)
                            pbar.update(1)
                        
        finally:
            await browser.close()

    global total_failures
    print(f"Total failures: {total_failures}")
    
    
    if shutdown_flag:
        print("Process interrupted. Progress saved.")
    else:
        print(f"Completed! Results saved to {output_file}")

if __name__ == "__main__":
    asyncio.run(main())
