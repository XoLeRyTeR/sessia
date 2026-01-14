import asyncio
import streamlit as st
import os
from dotenv import load_dotenv
from src.utils import process_uploaded_files
from src.vector_store import VectorStoreManager
from src.llm import QuestionAnswerer
from src.document_generator import generate_docx_report

# Загрузка переменных окружения
load_dotenv()

st.set_page_config(page_title="Подготовка к сессии", layout="wide")
st.title("📚 Генератор материалов для сессии")

# Боковая панель — настройки
with st.sidebar:
    st.header("⚙️ Настройки")

    api_key = os.getenv("OPENAI_API_KEY") or st.text_input(
        "OpenAI API Key", type="password"
    )

    model = st.selectbox(
        "Модель",
        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo","gpt-5"],
        help="gpt-4o-mini — быстро и дешево, gpt-4o — лучшее качество"
    )

if not api_key:
    st.warning("Пожалуйста, введите OpenAI API Key для продолжения.")
    st.stop()

# Инициализация менеджеров (пересоздаем при смене ключа/модели)
cache_key = f"{api_key[:8]}_{model}"
if st.session_state.get("cache_key") != cache_key:
    st.session_state.cache_key = cache_key
    st.session_state.vector_store_manager = VectorStoreManager(api_key)
    st.session_state.qa_engine = QuestionAnswerer(api_key, model=model)

# Боковая панель — загрузка файлов
with st.sidebar:
    st.header("📁 Загрузка материалов")
    uploaded_files = st.file_uploader(
        "Загрузите методички (PDF, DOCX)",
        type=["pdf", "docx","ppt","pptx"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 Обработать", disabled=not uploaded_files):
            with st.spinner("Создание базы знаний..."):
                documents = process_uploaded_files(uploaded_files)
                if documents:
                    st.session_state.vector_store_manager.create_vector_store(documents)
                    st.session_state.vector_store_manager.save_index()
                    st.success(f"✅ Загружено {len(documents)} документов!")
                else:
                    st.error("Не удалось извлечь документы.")

    with col2:
        if st.button("📂 Загрузить кэш"):
            if st.session_state.vector_store_manager.load_index():
                st.success("✅ Индекс загружен!")
            else:
                st.info("Кэш не найден.")

    # Статус базы знаний
    if st.session_state.vector_store_manager.vector_store:
        st.success("База знаний готова")
    else:
        st.info("База знаний не загружена")

# Основная область
st.header("📝 Список вопросов")
questions_input = st.text_area(
    "Введите вопросы (каждый с новой строки):",
    height=200,
    placeholder="Что такое полиморфизм?\nОпишите принципы ООП...",
)

if st.button("🚀 Сгенерировать ответы", type="primary"):
    if not st.session_state.vector_store_manager.vector_store:
        st.error("Сначала загрузите и обработайте материалы!")
    elif not questions_input.strip():
        st.error("Введите хотя бы один вопрос.")
    else:
        questions = [q.strip() for q in questions_input.split("\n") if q.strip()]

        progress = st.progress(0, text="Генерация ответов...")
        progress_placeholder = st.empty()

        def update_progress(completed, total):
            progress.progress(completed / total, text=f"Вопрос {completed}/{total}")

        async def generate_answers():
            retriever = st.session_state.vector_store_manager.get_retriever(k=4)
            results = await st.session_state.qa_engine.get_answers_batch_async(
                questions,
                retriever,
                max_concurrent=10,
                progress_callback=update_progress
            )
            return results

        # Запускаем асинхронную генерацию
        results = asyncio.run(generate_answers())

        qa_results = [
            (questions[i], result.answer, result.sources)
            for i, result in enumerate(results)
        ]

        st.session_state.qa_results = qa_results
        progress.empty()
        st.success("✅ Ответы сгенерированы!")

# Отображение результатов
if "qa_results" in st.session_state and st.session_state.qa_results:
    st.header("📄 Результаты")

    # Кнопка скачивания (используем только вопрос-ответ для docx)
    qa_pairs = [(q, a) for q, a, _ in st.session_state.qa_results]
    docx_file = generate_docx_report(qa_pairs)
    st.download_button(
        label="📥 Скачать ответы в DOCX",
        data=docx_file,
        file_name="ответы_к_сессии.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )

    # Предпросмотр с источниками
    for question, answer, sources in st.session_state.qa_results:
        with st.expander(question, expanded=False):
            st.markdown(answer)
            if sources:
                st.caption(f"📚 Источники: {', '.join(sources)}")

