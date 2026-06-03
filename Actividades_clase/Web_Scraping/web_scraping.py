# Ejercicio: Web Scraping
# Extraemos títulos y links de noticias de una página pública.
# Requiere: pip install requests beautifulsoup4

import requests
from bs4 import BeautifulSoup
import csv

URL = "https://news.ycombinator.com/"  # Hacker News (página pública de noticias tech)

def scrape_noticias(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    items = soup.select(".titleline > a")

    noticias = []
    for item in items[:10]:
        titulo = item.get_text(strip=True)
        link = item.get("href", "")
        if link.startswith("item?"):
            link = "https://news.ycombinator.com/" + link
        noticias.append({"titulo": titulo, "link": link})

    return noticias

def guardar_csv(noticias, archivo="noticias.csv"):
    with open(archivo, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["titulo", "link"])
        writer.writeheader()
        writer.writerows(noticias)
    print(f"Guardado en '{archivo}'")

noticias = scrape_noticias(URL)
print(f"=== {len(noticias)} noticias extraídas de {URL} ===\n")
for i, n in enumerate(noticias, 1):
    print(f"{i}. {n['titulo']}")
    print(f"   {n['link']}\n")

guardar_csv(noticias)
