import streamlit as st
import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from urllib.parse import urlparse

st.set_page_config(page_title="Оценка надежности новостей", page_icon="🕵️‍♂️")
st.title("🕵️‍♂️ ИИ-Сервис оценки надежности новостного сайта")
st.write("Введите ссылку на сайт и текст новости, чтобы узнать, можно ли ему доверять.")

@st.cache_resource
def load_models():
    with st.spinner("Загружаем модели... Пожалуйста, подождите 20 секунд."):
        news_url = "https://raw.githubusercontent.com/ykim6906076553/news-site/main/Fake_Real_Data.csv"
        urls_url = "https://raw.githubusercontent.com/ykim6906076553/news-site/main/malicious_phish_small.csv"
        
        try:
            df_news = pd.read_csv(news_url)
            df_news = df_news.rename(columns={"Text": "content"})
            df_news["label"] = df_news["label"].astype(str).str.lower().map({"fake": 0, "true": 1, "real": 1})
            df_news = df_news.dropna(subset=["label"])
            
            X_train, _, y_train, _ = train_test_split(
                df_news["content"], df_news["label"], test_size=0.2, random_state=42
            )
            vectorizer = TfidfVectorizer(max_features=5000)
            X_train_vec = vectorizer.fit_transform(X_train)
            model_news = LogisticRegression(max_iter=1000)
            model_news.fit(X_train_vec, y_train)
            
            df_urls = pd.read_csv(urls_url)
            df_urls = df_urls.sample(n=min(30000, len(df_urls)), random_state=42)
            df_urls["label"] = (df_urls["type"] == "benign").astype(int)
            
            def url_to_numbers(url):
                parsed = urlparse(str(url))
                return [
                    len(url), url.count('.'), url.count('/'), url.count('-'),
                    1 if "https" in url else 0,
                    1 if re.match(r"^\d+\.\d+\.\d+\.\d+", parsed.netloc) else 0,
                    1 if any(w in url.lower() for w in ["login", "verify", "update", "secure", "prize"]) else 0
                ]
            
            X_urls = np.array([url_to_numbers(u) for u in df_urls["url"]])
            y_urls = df_urls["label"]
            X_tr_u, _, y_tr_u, _ = train_test_split(X_urls, y_urls, test_size=0.2, random_state=42)
            model_url = RandomForestClassifier(n_estimators=50, random_state=42)
            model_url.fit(X_tr_u, y_tr_u)
            
            return model_news, vectorizer, model_url, url_to_numbers
        except Exception as e:
            st.error(f"Ошибка обучения моделей: {e}. Проверьте, что CSV-файлы загружены на GitHub.")
            st.stop()

try:
    model_news, vectorizer, model_url, url_to_numbers = load_models()
except Exception as e:
    st.error(f"Критическая ошибка: {e}")
    st.stop()

url_input = st.text_input("Ссылка на сайт (например, https://reuters.com):")
text_input = st.text_area("Текст новости (скопируйте заголовок и пару предложений):")

if st.button("Проверить надежность"):
    if not url_input:
        st.warning("Пожалуйста, введите ссылку на сайт.")
    else:
        url_feats = np.array([url_to_numbers(url_input)])
        prob_url = 1.0 - model_url.predict_proba(url_feats)[0][1]
        suspicious = [".tk", ".xyz", ".ml", ".ga", ".cf", "free-prize", "winner", "login", "verify"]
        if any(word in url_input.lower() for word in suspicious):
            prob_url = 0.1
        prob_news = 0.5
        if text_input:
            has_cyrillic = bool(re.search('[а-яА-Я]', text_input))
            if has_cyrillic:
                russian_fake_words = ["шок", "срочно", "вы не поверите", "жми", "тайна", "сенсация", "разоблачение"]
                russian_real_words = ["согласно", "сообщил", "заявил", "официально", "по данным", "мид", "суд", "минздрав"]
                text_lower = text_input.lower()
                bad_count = sum(1 for word in russian_fake_words if word in text_lower)
                good_count = sum(1 for word in russian_real_words if word in text_lower)
                if bad_count > 0:
                    prob_news = 0.1
                elif good_count > 0:
                    prob_news = 0.9
                else:
                    prob_news = 0.6
            else:
                text_vec = vectorizer.transform([text_input])
                prob_news = 1.0 - model_news.predict_proba(text_vec)[0][1]
        
        style_score = 0.5
        if text_input:
            if "!!!" in text_input or text_input.isupper():
                style_score = 0.1
            elif any(word in text_input.lower() for word in ["согласно", "сообщает", "reuters"]):
                style_score = 0.9
        
        if text_input:
            final_score = (prob_url * 0.3) + (prob_news * 0.4) + (style_score * 0.3)
        else:
            final_score = prob_url
            if any(z in url_input.lower() for z in ['.tk', '.xyz', '.ml', '.ga', '.cf']):
                final_score = 0.1
            domain_raw = url_input.lower().split('/')[0].replace('http://', '').replace('https://', '').replace('www.', '')
            domain_core = domain_raw.split('.')[0] if '.' in domain_raw else domain_raw
            vowels = sum(1 for c in domain_core if c in 'aeiouyаеёиоуыэюя')
            consonants = sum(1 for c in domain_core if c.isalpha() and c not in 'aeiouyаеёиоуыэюя')
            total = vowels + consonants
            has_consonant_cluster = bool(re.search(r'[bcdfghjklmnpqrstvwxz]{5,}', domain_core))
            high_consonant_ratio = (total > 0) and (consonants / total > 0.7)
            high_vowel_ratio = (total > 0) and (vowels / total > 0.6)
            too_long = len(domain_core) > 12 and not any(c.isdigit() or c == '-' for c in domain_core)
            trusted_domains = ['reuters', 'rbc', 'tass', 'ria', 'lenta', 'kommersant', 'vedomosti', 'bbc', 'cnn', 'nytimes', 'theguardian', 'forbes']
            is_trusted = any(t in domain_core for t in trusted_domains)
            if (has_consonant_cluster or high_consonant_ratio or high_vowel_ratio or too_long) and not is_trusted:
                final_score = 0.15

        st.subheader("Результат анализа:")
        st.progress(final_score)

        if final_score > 0.6:
            st.success(f"**Оценка: {final_score:.2f} / 1.0** — Источнику можно доверять.")
        elif final_score > 0.4:
            st.warning(f"**Оценка: {final_score:.2f} / 1.0** — Источник требует проверки.")
        else:
            st.error(f"**Оценка: {final_score:.2f} / 1.0** — Высокий риск фейка!")

        with st.expander("Посмотреть детали анализа"):
            st.write(f"Безопасность ссылки: {prob_url:.2f}")
            if text_input:
                st.write(f"Правдивость текста: {prob_news:.2f}")
                st.write(f"Стиль текста: {style_score:.2f}")
