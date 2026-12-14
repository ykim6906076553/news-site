import streamlit as st
import joblib
import numpy as np
import re
from urllib.parse import urlparse

try:
    model_news = joblib.load('model_news.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    model_url = joblib.load('model_url.pkl')
except:
    st.error("Ошибка: Файлы моделей не найдены. Сначала запусти обучение!")
    st.stop()

st.set_page_config(page_title="Оценка надежности новостей", page_icon="🕵️‍♂️")
st.title("🕵️‍♂️ ИИ-Сервис оценки надежности новостного сайта")
st.write("Введите ссылку на сайт и текст новости, чтобы узнать, можно ли ему доверять.")

url_input = st.text_input("Ссылка на сайт (например, https://reuters.com):")
text_input = st.text_area("Текст новости (скопируйте заголовок и пару предложений):")

def url_to_numbers(url):
    parsed = urlparse(str(url))
    return [
        len(url), url.count('.'), url.count('/'), url.count('-'),
        1 if "https" in url else 0,
        1 if re.match(r"^\d+\.\d+\.\d+\.\d+", parsed.netloc) else 0,
        1 if any(w in url.lower() for w in ["login", "verify", "update", "secure", "prize"]) else 0
    ]

if st.button("Проверить надежность"):
    if not url_input:
        st.warning("Пожалуйста, введите ссылку на сайт.")
    else:
        url_feats = np.array([url_to_numbers(url_input)])
        prob_url = 1.0 - model_url.predict_proba(url_feats)[0][1]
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
                    prob_news = 0.1 # Если есть кликбейт - ставим низкую оценку
                elif good_count > 0:
                    prob_news = 0.9 # Если есть официальные слова - ставим высокую
                else:
                    prob_news = 0.6 # Если просто нейтральный текст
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
        garbage_match = re.search(r'[bcdfghjklmnpqrstvwxz]{6,}', url_input.lower())
        if garbage_match:
            final_score = final_score * 0.2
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
