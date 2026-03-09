"""
Byomkesh Bot -- URL Scraper
Downloads a blog page and extracts all text, images, and audio files
into the input directory for pipeline processing.

Supports:
  • Full page text extraction (visible text, alt text, meta tags)
  • Image downloads (<img>, CSS background--image, <picture>, OpenGraph)
  • Audio downloads (<audio>, <source>, <a href="*.mp3">, embedded players)
  • Handles relative URLs, redirects, and common blog platforms
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

from config import Config

logger = logging.getLogger("byomkesh.url_scraper")


# ── Supported media extensions for link sniffing ─────────────────
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff", ".svg"}
_AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac", ".opus"}


# ── Public API ───────────────────────────────────────────────────

def scrape_url(url: str, output_dir: Path | str | None = None) -> Path:
    """
    Download a blog page and extract its content.

    Parameters
    --------------------
    url : str
        The URL of the blog page to scrape.
    output_dir : Path, optional
        Directory to save extracted files into.
        Defaults to ``Config.INPUT_DIR / <domain_slug>``.

    Returns
    --------------
    Path to the directory containing the extracted files.
    """
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        logger.error(
            "requests and beautifulsoup4 are required for URL scraping. "
            "Install them: pip install requests beautifulsoup4"
        )
        raise

    # Prepare output directory
    if output_dir:
        dest = Path(output_dir)
    else:
        slug = _url_to_slug(url)
        dest = Config.INPUT_DIR / slug

    dest.mkdir(parents=True, exist_ok=True)
    logger.info("Scraping URL: %s -> %s", url, dest)

    # ── Fetch the page ───────────────────────────────────────────
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
    }

    try:
        resp = requests.get(url, headers=headers, timeout=Config.SEARCH_TIMEOUT, allow_redirects=True)
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Failed to fetch URL %s: %s", url, exc)
        raise

    content_type = resp.headers.get("Content-Type", "")
    if "text/html" not in content_type and "application/xhtml" not in content_type:
        logger.warning("URL does not appear to be an HTML page (Content--Type: %s)", content_type)

    soup = BeautifulSoup(resp.text, "html.parser")
    base_url = resp.url  # after redirects

    # ── Extract text ─────────────────────────────────────────────
    text_content = _extract_text(soup, base_url)
    if text_content.strip():
        text_file = dest / "page_content.txt"
        text_file.write_text(text_content, encoding="utf-8")
        logger.info("Extracted %d chars of text -> %s", len(text_content), text_file.name)

    # Save raw HTML for reference only (with non-scannable extension
    # so the file handler doesn't pick it up as text input)
    html_file = dest / "page_raw.ref"
    html_file.write_text(resp.text, encoding="utf-8")

    # ── Extract and download images ──────────────────────────────
    image_urls = _find_image_urls(soup, base_url)
    img_count = _download_media(image_urls, dest, "image", headers)
    logger.info("Downloaded %d image(s).", img_count)

    # ── Extract and download audio ───────────────────────────────
    audio_urls = _find_audio_urls(soup, base_url)
    aud_count = _download_media(audio_urls, dest, "audio", headers)
    logger.info("Downloaded %d audio file(s).", aud_count)

    # ── Summary ──────────────────────────────────────────────────
    logger.info(
        "Scraping complete: %d text file(s), %d image(s), %d audio file(s) -> %s",
        1 if text_content.strip() else 0, img_count, aud_count, dest,
    )
    return dest


# ── Text extraction ──────────────────────────────────────────────

def _extract_text(soup, base_url: str) -> str:
    """
    Extract clean visible text from the page, including:
    - Page title and meta description
    - Main body / article text (paragraphs, headings, lists, tables)
    - Image alt text (may contain identifying info)

    Strategy:
    1. Grab metadata (title, description) from <head> first.
    2. Find the main content container BEFORE any destructive DOM cleanup
       (Blogger wraps posts inside a div.widget which would be destroyed
       by a naive sidebar purge).
    3. Clean scripts/styles only inside that container.
    4. Extract structured text from the cleaned container.
    """
    parts: List[str] = []

    # ── 1. Metadata (safe - never destroyed) ──────────────────────
    title = soup.find("title")
    if title and title.string:
        parts.append(f"Page Title: {title.string.strip()}")

    for meta in soup.find_all("meta"):
        name = (meta.get("name") or meta.get("property") or "").lower()
        content = meta.get("content", "").strip()
        if name in ("description", "og:description", "twitter:description") and content:
            parts.append(f"Meta Description: {content}")
        if name == "keywords" and content:
            parts.append(f"Meta Keywords: {content}")
        if name in ("author", "article:author") and content:
            parts.append(f"Meta Author: {content}")

    # ── 2. Find main content container BEFORE any decompose calls ─
    #    Order matters: most specific first.
    main_content = (
        soup.find(class_=re.compile(r"post-body|entry-content", re.I))
        or soup.find(id=re.compile(r"post-body", re.I))
        or soup.find("article")
        or soup.find(class_=re.compile(r"article-body|post-content|hentry", re.I))
        or soup.find("main")
        or soup.find(role="main")
        or soup.find(id=re.compile(r"main|content", re.I))
        or soup.find("body")
        or soup  # absolute fallback
    )

    logger.info(
        "Main content container: <%s class='%s' id='%s'> (%d chars raw)",
        getattr(main_content, 'name', '?'),
        main_content.get('class', '') if hasattr(main_content, 'get') else '',
        main_content.get('id', '') if hasattr(main_content, 'get') else '',
        len(main_content.get_text()),
    )

    # ── 3. Clean junk ONLY inside the content container ───────────
    #    Remove scripts, styles, and other noise from the container.
    for tag in main_content.find_all(
        ["script", "style", "nav", "footer", "header",
         "aside", "noscript", "iframe"]
    ):
        tag.decompose()

    # Remove sidebar / widget elements INSIDE the container (if any)
    for junk in main_content.find_all(
        attrs={"class": re.compile(
            r"sidebar|label-cloud|tag-cloud|popular-posts|"
            r"blog-pager|post-feeds|share-buttons|comments",
            re.I,
        )}
    ):
        junk.decompose()

    # ── 4. Structured text extraction ─────────────────────────────
    parts.append("\n------ Page Content ------\n")

    for element in main_content.find_all(
        ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th",
         "blockquote", "figcaption", "caption", "pre", "code",
         "span", "div", "b", "strong", "em", "i", "a"]
    ):
        # Skip elements that are parents of other block-level elements
        # to avoid duplicating text (e.g., a <div> wrapping a <p>)
        if element.name in ("div", "span", "a"):
            if element.find(["p", "h1", "h2", "h3", "h4", "h5", "h6",
                             "li", "td", "blockquote", "div"]):
                continue

        text = element.get_text(separator=" ", strip=True)
        if text and len(text) > 2:
            tag_name = element.name.upper()
            if element.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                parts.append(f"\n[{tag_name}] {text}")
            else:
                parts.append(text)

    # If structured extraction got very little, fall back to get_text()
    body_chars = sum(len(p) for p in parts)
    if body_chars < 500:
        logger.info(
            "Structured extraction too short (%d chars), "
            "falling back to get_text()", body_chars
        )
        body_text = main_content.get_text(separator="\n", strip=True)
        parts.append(body_text)

    # ── 5. Image alt / title text (may contain names) ─────────────
    for img in main_content.find_all("img"):
        alt = img.get("alt", "").strip()
        title_attr = img.get("title", "").strip()
        if alt and len(alt) > 2:
            parts.append(f"[Image alt] {alt}")
        if title_attr and len(title_attr) > 2:
            parts.append(f"[Image title] {title_attr}")

    # ── 6. Deduplicate consecutive identical lines ────────────────
    clean_parts: List[str] = []
    for p in parts:
        if not clean_parts or p != clean_parts[-1]:
            clean_parts.append(p)

    result = "\n".join(clean_parts)

    # Safety cap
    MAX_TEXT = 500_000
    if len(result) > MAX_TEXT:
        logger.warning(
            "Extracted text is %d chars, truncating to %d",
            len(result), MAX_TEXT,
        )
        result = result[:MAX_TEXT] + "\n\n[... truncated for processing ...]"

    return result


# ── Image URL discovery ──────────────────────────────────────────

def _find_image_urls(soup, base_url: str) -> Set[str]:
    """Find all image URLs in the page."""
    urls: Set[str] = set()

    # <img src="..."> and <img data--src="..."> (lazy loading)
    for img in soup.find_all("img"):
        for attr in ("src", "data-src", "data-lazy-src", "data-original"):
            src = img.get(attr, "").strip()
            if src and not src.startswith("data:"):
                urls.add(urljoin(base_url, src))

    # <picture> -> <source srcset="...">
    for source in soup.find_all("source"):
        srcset = source.get("srcset", "")
        for part in srcset.split(","):
            src = part.strip().split()[0] if part.strip() else ""
            if src and not src.startswith("data:"):
                urls.add(urljoin(base_url, src))

    # OpenGraph / Twitter Card images
    for meta in soup.find_all("meta"):
        prop = (meta.get("property") or meta.get("name") or "").lower()
        if prop in ("og:image", "twitter:image", "twitter:image:src"):
            content = meta.get("content", "").strip()
            if content:
                urls.add(urljoin(base_url, content))

    # Links to image files
    for a in soup.find_all("a", href=True):
        href = a["href"]
        ext = Path(urlparse(href).path).suffix.lower()
        if ext in _IMAGE_EXTS:
            urls.add(urljoin(base_url, href))

    # CSS background--image: url(...)
    for tag in soup.find_all(style=True):
        style = tag["style"]
        for m in re.finditer(r"url\(['\"]?([^)'\"]+ )['\"]?\)", style):
            src = m.group(1).strip()
            if not src.startswith("data:"):
                urls.add(urljoin(base_url, src))

    # Filter out tiny tracking pixels (1x1) and icons
    filtered = set()
    for u in urls:
        # Skip known tracking / icon patterns
        lower = u.lower()
        if any(skip in lower for skip in ("pixel", "tracker", "beacon", "1x1", "spacer", "favicon")):
            continue
        filtered.add(u)

    return filtered


# ── Audio URL discovery ──────────────────────────────────────────

def _find_audio_urls(soup, base_url: str) -> Set[str]:
    """Find all audio file URLs in the page."""
    urls: Set[str] = set()

    # <audio src="...">
    for audio in soup.find_all("audio"):
        src = audio.get("src", "").strip()
        if src:
            urls.add(urljoin(base_url, src))

    # <audio> -> <source src="...">
    for source in soup.find_all("source"):
        src = source.get("src", "").strip()
        src_type = source.get("type", "").lower()
        if src and ("audio" in src_type or Path(urlparse(src).path).suffix.lower() in _AUDIO_EXTS):
            urls.add(urljoin(base_url, src))

    # <a href="*.mp3"> etc.
    for a in soup.find_all("a", href=True):
        href = a["href"]
        ext = Path(urlparse(href).path).suffix.lower()
        if ext in _AUDIO_EXTS:
            urls.add(urljoin(base_url, href))

    # <iframe> with known audio platforms (SoundCloud, etc.)
    for iframe in soup.find_all("iframe"):
        src = iframe.get("src", "").lower()
        if any(platform in src for platform in ("soundcloud", "spotify", "audioboom", "podbean")):
            logger.info("Found embedded audio player (iframe): %s", src[:100])
            # Can't directly download from embeds, but log it

    # <embed> or <object> with audio types
    for embed in soup.find_all(["embed", "object"]):
        src = embed.get("src") or embed.get("data") or ""
        etype = embed.get("type", "").lower()
        if src and ("audio" in etype or Path(urlparse(src).path).suffix.lower() in _AUDIO_EXTS):
            urls.add(urljoin(base_url, src))

    return urls


# ── Media downloader ─────────────────────────────────────────────

def _download_media(
    urls: Set[str],
    dest: Path,
    media_type: str,
    headers: dict,
) -> int:
    """Download media files from URLs. Returns count of successfully downloaded files."""
    import requests

    count = 0
    for url in urls:
        try:
            # Generate a clean filename
            filename = _url_to_filename(url, media_type)
            filepath = dest / filename

            # Skip if already downloaded
            if filepath.exists():
                count += 1
                continue

            resp = requests.get(url, headers=headers, timeout=Config.SEARCH_TIMEOUT, stream=True)
            resp.raise_for_status()

            # Verify content type
            ct = resp.headers.get("Content-Type", "").lower()
            if media_type == "image" and "image" not in ct and "octet-stream" not in ct:
                logger.debug("Skipping non--image content: %s (%s)", url[:80], ct)
                continue
            if media_type == "audio" and "audio" not in ct and "octet-stream" not in ct:
                logger.debug("Skipping non--audio content: %s (%s)", url[:80], ct)
                continue

            # Check file size (skip if > 100MB)
            content_length = int(resp.headers.get("Content-Length", 0))
            if content_length > 100 * 1024 * 1024:
                logger.warning("Skipping oversized file (%d MB): %s", content_length // (1024*1024), url[:80])
                continue

            # Write file
            with open(filepath, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    f.write(chunk)

            # Verify it's not a tiny file (likely an error page)
            if filepath.stat().st_size < 100:
                filepath.unlink()
                continue

            count += 1
            logger.debug("Downloaded: %s -> %s", url[:80], filename)

        except Exception as exc:
            logger.debug("Failed to download %s: %s", url[:80], exc)

    return count


# ── Helpers ──────────────────────────────────────────────────────

def _url_to_slug(url: str) -> str:
    """Convert a URL to a filesystem--safe directory name."""
    parsed = urlparse(url)
    domain = parsed.netloc.replace("www.", "")
    path = parsed.path.strip("/").replace("/", "_")
    slug = re.sub(r"[^\w\-.]", "_", f"{domain}_{path}" if path else domain)
    return slug[:80]  # cap length


def _url_to_filename(url: str, media_type: str) -> str:
    """Generate a unique filename for a downloaded media file."""
    parsed = urlparse(url)
    original_name = Path(parsed.path).name

    # Clean up the filename
    if original_name and len(original_name) < 100:
        # Keep original extension
        name = re.sub(r"[^\w\-.]", "_", original_name)
    else:
        # Generate from URL hash
        url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
        ext = _guess_extension(url, media_type)
        name = f"{media_type}_{url_hash}{ext}"

    # Ensure it has a valid extension
    ext = Path(name).suffix.lower()
    valid_exts = _IMAGE_EXTS if media_type == "image" else _AUDIO_EXTS
    if ext not in valid_exts:
        fallback_ext = ".jpg" if media_type == "image" else ".mp3"
        name = f"{Path(name).stem}{fallback_ext}"

    return name


def _guess_extension(url: str, media_type: str) -> str:
    """Guess file extension from URL."""
    parsed = urlparse(url)
    ext = Path(parsed.path).suffix.lower()
    if ext:
        return ext
    return ".jpg" if media_type == "image" else ".mp3"


# ── URL heading grabber for PII detection ────────────────────────

def grab_linked_url_headings(
    soup,
    base_url: str,
    max_urls: int = 30,
    timeout: int = 8,
) -> List[Dict[str, str]]:
    """
    Find all outbound/internal links on the page, fetch their titles/headings,
    and return them for PII analysis.

    This is important because linked blog posts often have titles like:
      "Dr. Monjit Mukherjee's Case Report on Patient Ravi Kumar"
    which leaks PII even if the current page is de-identified.

    Returns a list of dicts:
      [{"url": "...", "link_text": "...", "page_title": "...", "h1": "..."}]
    """
    import requests

    results: List[Dict[str, str]] = []
    seen_urls: Set[str] = set()

    # Skip these domains -- they won't have patient PIIs
    SKIP_DOMAINS = {
        "google.com", "facebook.com", "twitter.com", "instagram.com",
        "youtube.com", "linkedin.com", "pinterest.com", "reddit.com",
        "github.com", "stackoverflow.com", "wikipedia.org",
        "whatsapp.com", "t.me", "telegram.org",
        "fonts.googleapis.com", "ajax.googleapis.com", "cdn.jsdelivr.net",
        "cdnjs.cloudflare.com", "maxcdn.bootstrapcdn.com",
        "w3.org", "schema.org", "creativecommons.org",
        "blogger.com", "draft.blogger.com",
    }

    # Collect all <a href="..."> links
    all_links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue

        full_url = urljoin(base_url, href)
        parsed = urlparse(full_url)

        # Skip non-HTTP, media files, and already-seen URLs
        if parsed.scheme not in ("http", "https"):
            continue
        ext = Path(parsed.path).suffix.lower()
        if ext in _IMAGE_EXTS | _AUDIO_EXTS | {".pdf", ".doc", ".docx", ".zip"}:
            continue
        if full_url in seen_urls:
            continue

        # Skip known non-relevant domains
        domain = parsed.netloc.lower().replace("www.", "")
        if any(skip in domain for skip in SKIP_DOMAINS):
            continue

        # Skip the current page itself
        if full_url.rstrip("/") == base_url.rstrip("/"):
            continue

        seen_urls.add(full_url)
        link_text = a.get_text(strip=True)[:200]
        all_links.append((full_url, link_text))

    if not all_links:
        logger.info("No outbound links found to check for PII headings.")
        return results

    # Cap the number of URLs to fetch
    all_links = all_links[:max_urls]
    logger.info("Fetching headings from %d linked URL(s)...", len(all_links))

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
    }

    for url, link_text in all_links:
        entry = {
            "url": url,
            "link_text": link_text,
            "page_title": "",
            "h1": "",
        }

        try:
            resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
            resp.raise_for_status()

            ct = resp.headers.get("Content-Type", "")
            if "text/html" not in ct:
                continue

            from bs4 import BeautifulSoup
            page_soup = BeautifulSoup(resp.text[:50000], "html.parser")

            # Extract <title>
            title_tag = page_soup.find("title")
            if title_tag and title_tag.string:
                entry["page_title"] = title_tag.string.strip()[:300]

            # Extract first <h1>
            h1 = page_soup.find("h1")
            if h1:
                entry["h1"] = h1.get_text(strip=True)[:300]

            # Also grab <h2> headings (some blogs use h2 for post titles)
            h2s = page_soup.find_all("h2", limit=3)
            h2_texts = [h.get_text(strip=True)[:200] for h in h2s if h.get_text(strip=True)]
            if h2_texts:
                entry["h2_headings"] = h2_texts

            # Grab meta description (often contains patient details)
            meta_desc = page_soup.find("meta", attrs={"name": "description"})
            if meta_desc and meta_desc.get("content"):
                entry["meta_description"] = meta_desc["content"].strip()[:500]

            results.append(entry)
            logger.debug("Fetched heading from %s: title='%s'",
                        url[:60], entry["page_title"][:60])

        except Exception as exc:
            logger.debug("Failed to fetch heading from %s: %s", url[:60], exc)
            # Still record the link text -- it might contain PII
            if link_text and len(link_text) > 3:
                results.append(entry)

    logger.info("Grabbed headings from %d linked URL(s).", len(results))
    return results
