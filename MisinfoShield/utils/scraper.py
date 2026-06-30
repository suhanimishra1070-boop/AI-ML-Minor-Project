import requests
from bs4 import BeautifulSoup
import re

def extract_text_from_url(url):
    """
    Extract main text content from any public URL.
    Returns (text, error) — one will always be None.
    """
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, 'html.parser')

        # Remove scripts, styles, nav, footer
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()

        # Get all paragraph text
        paragraphs = soup.find_all('p')
        text = ' '.join([p.get_text() for p in paragraphs])

        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        if len(text) < 100:
            return None, "Not enough text found on this page."

        return text, None

    except requests.exceptions.Timeout:
        return None, "Request timed out. Try a different URL."
    except requests.exceptions.ConnectionError:
        return None, "Could not connect. Check the URL."
    except Exception as e:
        return None, f"Error: {str(e)}"
