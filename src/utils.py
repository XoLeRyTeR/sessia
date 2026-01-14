import os
import tempfile
import logging
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredPowerPointLoader

logger = logging.getLogger(__name__)

# Маппинг расширений на загрузчики
LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".ppt": UnstructuredPowerPointLoader,
    ".pptx": UnstructuredPowerPointLoader,
}


def process_uploaded_files(uploaded_files: list) -> list:
    """
    Принимает список загруженных файлов (Streamlit UploadedFile)
    и возвращает список LangChain документов с метаданными.
    """
    documents = []

    for file in uploaded_files:
        tmp_file_path = None
        try:
            suffix = Path(file.name).suffix.lower()
            loader_class = LOADERS.get(suffix)

            if not loader_class:
                logger.warning(f"Неподдерживаемый формат: {file.name}")
                continue

            # Создаем временный файл
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
                tmp_file.write(file.read())
                tmp_file_path = tmp_file.name

            # Загружаем документ
            loader = loader_class(tmp_file_path)
            docs = loader.load()

            # Добавляем метаданные об источнике
            for doc in docs:
                doc.metadata["source_file"] = file.name

            documents.extend(docs)
            logger.info(f"Загружено {len(docs)} страниц из {file.name}")

        except Exception as e:
            logger.error(f"Ошибка обработки {file.name}: {e}")
        finally:
            # Гарантированно удаляем временный файл
            if tmp_file_path and os.path.exists(tmp_file_path):
                os.unlink(tmp_file_path)

    return documents

