from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


class VectorStoreManager:
    def __init__(
        self,
        api_key: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        self.embeddings = OpenAIEmbeddings(api_key=api_key)
        self.vector_store = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def create_vector_store(self, documents: list):
        """Создает векторную базу знаний из списка документов LangChain."""
        if not documents:
            return None

        chunks = self.text_splitter.split_documents(documents)
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        return self.vector_store

    def save_index(self, path: str = "data/faiss_index"):
        """Сохраняет индекс на диск для повторного использования."""
        if self.vector_store:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.vector_store.save_local(path)

    def load_index(self, path: str = "data/faiss_index") -> bool:
        """Загружает индекс с диска. Возвращает True при успехе."""
        if Path(path).exists():
            self.vector_store = FAISS.load_local(
                path, self.embeddings, allow_dangerous_deserialization=True
            )
            return True
        return False

    def get_retriever(self, k: int = 4, score_threshold: float | None = None):
        """
        Возвращает retriever для поиска похожих документов.

        Args:
            k: количество возвращаемых документов
            score_threshold: минимальный порог релевантности (0-1)
        """
        if not self.vector_store:
            return None

        search_kwargs = {"k": k}
        if score_threshold is not None:
            return self.vector_store.as_retriever(
                search_type="similarity_score_threshold",
                search_kwargs={"score_threshold": score_threshold, "k": k},
            )
        return self.vector_store.as_retriever(search_kwargs=search_kwargs)

