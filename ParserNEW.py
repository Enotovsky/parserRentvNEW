import time
import re
import pandas as pd
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings("ignore", message="Unverified HTTPS request")

import nltk
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

import pymorphy3
morph = pymorphy3.MorphAnalyzer()

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup, Tag

from sklearn.feature_extraction.text import CountVectorizer


def get_news_links_and_titles(driver, base_url, num_titles):
    driver.get(base_url)

    wait = WebDriverWait(driver, 15)
    try:
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "body")))
        print("Страница загружена, начинаем прокрутку.")
    except Exception as e:
        print(f"Ошибка загрузки: {e}")
        return [], []

    print("Прокрутка страницы...")
    last_height = driver.execute_script("return document.body.scrollHeight")
    scroll_pause_time = 0.5
    max_scrolls = 12
    scrolls_done = 0

    while scrolls_done < max_scrolls:
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(scroll_pause_time)
        new_height = driver.execute_script("return document.body.scrollHeight")
        if new_height == last_height:
            break
        last_height = new_height
        scrolls_done += 1

    print("Прокрутка завершена")

    soup = BeautifulSoup(driver.page_source, 'html.parser')

    titles = []
    links = []
    seen_links = set()

    def traverse_for_news(element):
        if isinstance(element, Tag):
            if element.name == 'div' and 'top-news' in element.get('class', []):
                header_div = element.find('div', class_='news-header')
                if header_div:
                    body_div = header_div.find('div', class_='news-header__body')
                    if body_div:
                        title_wrapper_div = body_div.find('div', class_='news__title news-header__author__wrapper')
                        if title_wrapper_div:
                            link_tag = title_wrapper_div.find('a', href=True)
                            if link_tag:
                                title_tag = link_tag.find('h2', class_='go_to_edit news-header__link normal-font')
                                if title_tag:
                                    title = title_tag.get_text(strip=True)
                                else:
                                    title = link_tag.get_text(strip=True)

                                href = link_tag.get('href')
                                if title and href and href.startswith('/'):
                                    full_href = 'https://ren.tv' + href
                                    if full_href not in seen_links:
                                        titles.append(title)
                                        links.append(full_href)
                                        seen_links.add(full_href)
                for child in element.children:
                    traverse_for_news(child)
                return

            if element.name == 'a' and 'news__link' in element.get('class', []):
                title_div = element.find('div', class_='go_to_edit news__title')
                if title_div:
                    title = title_div.get_text(strip=True)
                else:
                    title = element.get_text(strip=True)

                href = element.get('href')
                if title and href and href.startswith('/'):
                    full_href = 'https://ren.tv' + href
                    if full_href not in seen_links:
                        titles.append(title)
                        links.append(full_href)
                        seen_links.add(full_href)
                return

            is_inside_top_news = False
            parent = element.parent
            while parent and parent != soup:
                if parent.name == 'div' and 'top-news' in parent.get('class', []):
                    is_inside_top_news = True
                    break
                parent = parent.parent

            if not is_inside_top_news and element.name == 'div' and 'news-header' in element.get('class', []):
                link_tag = element.find('a', class_='news-header__link')
                if not link_tag:
                    link_tag = element.find('a', class_='news-frame__link')
                if link_tag and link_tag.get('href'):
                    title_tag = element.find('h2', class_='go_to_edit news-header__link normal-font')
                    if title_tag:
                        title = title_tag.get_text(strip=True)
                    else:
                        title = link_tag.get_text(strip=True)

                    href = link_tag.get('href')
                    if title and href and href.startswith('/'):
                        full_href = 'https://ren.tv' + href
                        if full_href not in seen_links:
                            titles.append(title)
                            links.append(full_href)
                            seen_links.add(full_href)
                for child in element.children:
                    traverse_for_news(child)
                return

            for child in element.children:
                traverse_for_news(child)

    traverse_for_news(soup)
    return titles[:num_titles], links[:num_titles]

def get_article_content(driver, article_url):
    driver.get(article_url)
    try:
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        article_text_container = soup.find('div', class_='widgets__item__text__inside')
        if article_text_container:
            paragraphs = article_text_container.find_all('p')
            content_parts = [p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)]
            return '\n\n'.join(content_parts)
        else:
            return ""
    except Exception as e:
        print(f"Ошибка в статье {article_url}: {e}")
        return ""


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^а-яё\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


STOP_WORDS = set(stopwords.words('russian'))
STOP_WORDS.update({'это', 'как', 'так', 'также', 'ещё', 'еще', 'только', 'даже', 'очень'})


def tokenize(text):
    if not text:
        return []
    tokens = word_tokenize(text, language="english")
    tokens = [t.lower() for t in tokens if t.isalpha() and len(t) > 2]
    return [t for t in tokens if t not in STOP_WORDS]


def lemmatize(tokens):
    lemmas = []
    for t in tokens:
        try:
            lemmas.append(morph.parse(t)[0].normal_form)
        except:
            lemmas.append(t)
    return lemmas


if __name__ == "__main__":
    print("Запуск парсинга 50 новостей с ren.tv (автоматический драйвер)...")

    chrome_options = Options()
    chrome_options.add_argument("--headless=new")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("--window-size=1920,1080")

    driver = webdriver.Chrome(options=chrome_options)

    try:
        titles, links = get_news_links_and_titles(driver, "https://ren.tv/news", 50)

        if not titles:
            raise RuntimeError("Не удалось найти ни одного заголовка.")

        print(f"\nПолучено {len(titles)} заголовков:")
        for i, t in enumerate(titles[:5], 1):
            print(f"{i}. {t}")

        print("\nСкачивание текстов статей...")
        contents = []
        for url in links:
            text = get_article_content(driver, url)
            contents.append(text)

        df = pd.DataFrame({'title': titles, 'link': links, 'text': contents})
        print(f"DataFrame создан: {df.shape}")

        df['cleaned'] = df['text'].apply(clean_text)
        df['tokens'] = df['cleaned'].apply(tokenize)
        df['lemmas'] = df['tokens'].apply(lemmatize)
        df['lemmas_text'] = df['lemmas'].apply(lambda x: ' '.join(x))

        all_lemmas = [w for lemmas in df['lemmas'] for w in lemmas]
        freq = Counter(all_lemmas)
        print(f"\nСловарь: {len(freq)} слов")
        print(f"Топ-10: {freq.most_common(10)}")

        vectorizer = CountVectorizer(max_features=1000)
        X = vectorizer.fit_transform(df['cleaned'])
        bow = pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())
        print(f"BoW: {X.shape}")

        dim = 300
        emb = np.zeros((len(df), dim))
        emb_df = pd.DataFrame(emb, columns=[f'emb_{i}' for i in range(dim)])
        print(f"Эмбеддинги: {emb_df.shape}")

        df_final = pd.concat([df, bow, emb_df], axis=1)
        print(f"\nГотово! Итог: {df_final.shape}")

        print("\nПримеры:")
        print(df_final[['title', 'cleaned']].head(50))


    finally:
        driver.quit()