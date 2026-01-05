from typing import Any, Dict, List
from pydantic import BaseModel, Field, ValidationError
import os, json, requests
from dotenv import load_dotenv
from bs4 import BeautifulSoup as bs
from selenium import webdriver
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager
from langchain_core.tools import tool

LINK_LIMIT = 3

@tool()
def get_search(query: str) -> List[Dict[str, Any]]:
    """구글 커스텀 검색 API로 질의를 수행하고 결과를 요약한다."""
    
    load_dotenv()

    GOOGLE_SEARCH_API_KEY = os.getenv("GOOGLE_SEARCH_API_KEY")
    CX = os.getenv("CX")
    
    query = query.strip()
    # print(query)

    Trash_Link = ["tistory", "kin", "youtube", "blog", "book", "dcinside", "fmkorea", "ruliweb", "theqoo", "clien", "mlbpark", "instiz", "todayhumor", "wikipedia", "namu"] 
    headers = { 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36' }

    start_pages = [1]

    titles = []
    links = []

    for start_page in start_pages:
        url = f"https://www.googleapis.com/customsearch/v1?key={GOOGLE_SEARCH_API_KEY}&cx={CX}&q={query}&start={start_page}"
        google_search = requests.get(url=url, headers=headers).json()
        search_items = google_search.get('items')
        if search_items:
            try:
                for search_item in search_items:
                    linkOfItem = search_item.get('link')
                    if any(trash in linkOfItem for trash in Trash_Link):
                        continue
                    titleOfItem = search_item.get('title')
                    titles.append(titleOfItem)
                    links.append(linkOfItem)
                print(f'Success to seaching {start_page}-{start_page+9} pages')
            except Exception as e:
                print(e)
        
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("window-size=1920x1080")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")

    driver = None
    result = []

    if len(links) > 0:
        try:
            driver = webdriver.Chrome(service=ChromeService(ChromeDriverManager().install()), options=chrome_options)
            links = links[:LINK_LIMIT]
            for i, link in enumerate(links):
                try:
                    print(f'Scraping ({i+1}/{len(links)}): {link}')
                    driver.get(link)

                    WebDriverWait(driver, 10).until(
                        EC.presence_of_element_located((By.TAG_NAME, "body"))
                    )

                    html = driver.page_source
                    soup = bs(html.encode('utf-8'), 'html.parser')

                    for script_of_style in soup(['script','style']):
                        script_of_style.decompose()

                    text = soup.get_text(separator=' ', strip=True)

                    result.append({'title': titles[i], 'text': text})
                except Exception as e:
                    print(f"[Error] Failed to process {link}. Error:{e}")
                    continue
        except Exception as e:
            print(f"[Critical Error] Selenium driver failed: {e}")
        finally:
            if driver: driver.quit()

    # llm에 전하는 정보 확인
    # for r in result:
    #     print(r.get('title'))
    #     print('\n')

    return result