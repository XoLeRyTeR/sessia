from docx import Document
from docx.shared import Pt
from io import BytesIO

def generate_docx_report(qa_pairs: list) -> BytesIO:
    """
    Генерирует DOCX файл с вопросами и ответами.
    qa_pairs: список кортежей (вопрос, ответ)
    """
    doc = Document()
    doc.add_heading('Материалы для подготовки к сессии', 0)

    for i, (question, answer) in enumerate(qa_pairs, 1):
        # Заголовок "Вопрос N"
        doc.add_heading(f'Вопрос {i}', level=1)

        # Сам вопрос выделенным шрифтом (курсив + жирный)
        p = doc.add_paragraph()
        run = p.add_run(question)
        run.bold = True
        run.italic = True

        # Ответ
        p = doc.add_paragraph()
        parts = answer.split('**')
        for idx, part in enumerate(parts):
            run = p.add_run(part)
            if idx % 2 == 1:
                # Жирный шрифт и размер чуть больше (для выделения)
                run.bold = True
                run.font.size = Pt(12)
            else:
                # Обычный текст, фиксируем размер 11 (стандартный для многих документов)
                run.font.size = Pt(11)

        doc.add_paragraph() # Пустая строка для разделения

    # Сохраняем в память
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
