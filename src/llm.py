import asyncio
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


@dataclass
class AnswerResult:
    """Результат ответа с источниками."""
    answer: str
    sources: list[str]


def format_docs(docs) -> str:
    """Форматирует документы в единую строку контекста."""
    return "\n\n".join(doc.page_content for doc in docs)


def extract_sources(docs) -> list[str]:
    """Извлекает уникальные источники из документов."""
    sources = set()
    for doc in docs:
        if source := doc.metadata.get("source_file"):
            sources.add(source)
    return list(sources)


class QuestionAnswerer:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.llm = ChatOpenAI(
            temperature=0,
            model=model,
            api_key=api_key,
        )

        self.prompt = ChatPromptTemplate.from_messages([ ("system", """Ты — опытный преподаватель, помогающий студентам готовиться к сессии. Твоя цель — сформировать идеальный ответ на экзаменационный билет, используя только предоставленные материалы. **Инструкции:** 1. **Только контекст:** Отвечай ИСКЛЮЧИТЕЛЬНО на основе приведенного текста. 2. **Структура:** - Дай четкое определение (если применимо). - Раскрой суть вопроса по пунктам (используй списки). - Приведи примеры из текста, если они есть. 3. **Отсутствие данных:** Если информации нет, так и напиши: "В материалах нет ответа на этот вопрос". 4. **Стиль:** Четкий, структурированный, научный, с выделением главного **жирным шрифтом**."""), ("human", """Контекст: {context} Вопрос: {question} Ответ:""") ])

        self._chain_cache = {}

    def get_answer(self, question: str, retriever) -> str:
        """Отвечает на вопрос, возвращает только текст ответа."""
        result = self.get_answer_with_sources(question, retriever)
        return result.answer

    def get_answer_with_sources(self, question: str, retriever) -> AnswerResult:
        """
        Отвечает на вопрос с указанием источников.
        Использует LCEL (LangChain Expression Language).
        """
        if not retriever:
            return AnswerResult(
                answer="Сначала загрузите материалы для создания базы знаний.",
                sources=[]
            )

        # Получаем документы для извлечения источников
        docs = retriever.invoke(question)
        sources = extract_sources(docs)
        context = format_docs(docs)

        # Формируем ответ
        chain = self.prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return AnswerResult(answer=answer, sources=sources)

    async def get_answer_with_sources_async(self, question: str, retriever) -> AnswerResult:
        """
        Асинхронно отвечает на вопрос с указанием источников.
        """
        if not retriever:
            return AnswerResult(
                answer="Сначала загрузите материалы для создания базы знаний.",
                sources=[]
            )

        # Получаем документы для извлечения источников
        docs = retriever.invoke(question)
        sources = extract_sources(docs)
        context = format_docs(docs)

        # Формируем ответ асинхронно
        chain = self.prompt | self.llm | StrOutputParser()
        answer = await chain.ainvoke({"context": context, "question": question})

        return AnswerResult(answer=answer, sources=sources)

    async def get_answers_batch_async(
        self,
        questions: list[str],
        retriever,
        max_concurrent: int = 10,
        progress_callback=None
    ) -> list[AnswerResult]:
        """
        Асинхронно обрабатывает список вопросов с ограничением параллельных запросов.

        Args:
            questions: Список вопросов
            retriever: Ретривер для поиска документов
            max_concurrent: Максимальное количество одновременных запросов (по умолчанию 10)
            progress_callback: Функция обратного вызова для отслеживания прогресса
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        results = [None] * len(questions)
        completed = 0

        async def process_question(index: int, question: str):
            nonlocal completed
            async with semaphore:
                result = await self.get_answer_with_sources_async(question, retriever)
                results[index] = result
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(questions))
                return result

        tasks = [
            process_question(i, q) for i, q in enumerate(questions)
        ]
        await asyncio.gather(*tasks)

        return results

