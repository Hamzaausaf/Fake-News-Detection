"""URL scraping for news article extraction."""
import re
from typing import Optional, Dict, Any, Tuple

# Headers that look like a normal browser (reduces blocking)
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _short_error(e: Exception) -> str:
    """Turn exception into a short user-friendly message."""
    msg = str(e).strip() or type(e).__name__
    if "timed out" in msg.lower() or "timeout" in msg.lower():
        return "Request timed out. Try again or use a different URL."
    if "403" in msg or "forbidden" in msg.lower():
        return "Access denied (403). This site may block automated requests."
    if "404" in msg or "not found" in msg.lower():
        return "Page not found (404). Check the URL."
    if "ssl" in msg.lower() or "certificate" in msg.lower():
        return "Secure connection failed. The site may be unsafe or misconfigured."
    if "connection" in msg.lower() or "refused" in msg.lower():
        return "Could not connect to the server. Check the URL and your internet."
    if len(msg) > 80:
        msg = msg[:77] + "..."
    return msg


def scrape_with_newspaper3k(url: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Try to extract article using newspaper3k. Returns (result, error_message)."""
    try:
        from newspaper import Article
        article = Article(url)
        article.download()
        article.parse()
        text = (article.text or "").strip()
        if len(text) < 30:
            return None, "Article text too short or empty."
        return {
            "title": article.title or "",
            "text": text,
            "success": True,
            "source": "newspaper3k",
        }, None
    except Exception as e:
        return None, _short_error(e)


def scrape_with_beautifulsoup(url: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Fallback: extract main text using BeautifulSoup + requests. Returns (result, error_message)."""
    try:
        import requests
        from bs4 import BeautifulSoup
        r = requests.get(url, headers=REQUEST_HEADERS, timeout=15)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        title = ""
        for tag in (soup.find("h1"), soup.find("title")):
            if tag:
                title = tag.get_text(strip=True)
                break
        # Try common content containers
        body = (
            soup.find("article")
            or soup.find("main")
            or soup.find("div", class_=re.compile(r"article|content|post|story", re.I))
            or soup.find("div", itemprop="articleBody")
        )
        if body:
            text = body.get_text(separator=" ", strip=True)
        else:
            # Fallback: all paragraphs
            paras = soup.find_all("p")
            text = " ".join(p.get_text(strip=True) for p in paras if p.get_text(strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) < 30:
            return None, "Could not find enough article text on the page."
        return {
            "title": title,
            "text": text,
            "success": True,
            "source": "beautifulsoup",
        }, None
    except Exception as e:
        return None, _short_error(e)


def _looks_like_pasted_text(s: str) -> bool:
    """Guess if the user pasted article text instead of a URL."""
    s = (s or "").strip()
    if len(s) > 400:
        return True
    if s.count(" ") > 3:
        return True
    if not ("." in s and any(c in s for c in (".com", ".org", ".in", ".net", ".co"))):
        if any(s.lower().startswith(w) for w in ("breaking", "shocking", "news", "the ", "a ")):
            return True
    return False


def scrape_url(url: str) -> Dict[str, Any]:
    """
    Extract title and article text from URL.
    Tries newspaper3k first, then BeautifulSoup.
    On failure returns success=False and a specific error message.
    """
    url = (url or "").strip()
    if not url:
        return {"title": "", "text": "", "success": False, "error": "Please enter a URL."}
    if _looks_like_pasted_text(url):
        return {
            "title": "",
            "text": "",
            "success": False,
            "error": "This looks like article text, not a web link. Use the Text Input tab and paste your text there.",
        }
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    result, err1 = scrape_with_newspaper3k(url)
    if result and result.get("text", "").strip():
        return result
    result, err2 = scrape_with_beautifulsoup(url)
    if result and result.get("text", "").strip():
        return result
    # Prefer the more specific error
    error = err2 or err1 or "Could not extract article content from URL."
    error += " Try copying the article text and using the Text Input tab instead."
    return {
        "title": "",
        "text": "",
        "success": False,
        "error": error,
    }
