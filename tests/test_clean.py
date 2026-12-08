import json
import tempfile
import unittest
from pathlib import Path

from src.clean import clean_article, process_corpus


class CleanArticleTests(unittest.TestCase):
    def test_tables_extraction(self) -> None:
        source = """Вводный текст.
{| class="wikitable"
|+ Тестовая таблица
|-
! Имя !! Значение
|-
| [[Альфа]] || 42
|}
Текст после таблицы.
"""

        body, categories, sections, tables = clean_article(source)

        self.assertEqual(categories, [])
        self.assertEqual(sections, [])
        self.assertNotIn("Тестовая таблица", body)
        self.assertNotIn("Альфа", body)
        self.assertIn("Вводный текст", body)
        self.assertIn("Текст после таблицы", body)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["caption"], "Тестовая таблица")
        self.assertIn("Альфа", tables[0]["text"])
        self.assertIn("42", tables[0]["text"])

    def test_removes_px(self) -> None:
        source = """Размеры 170px, 20 px и 200×300PX.
{| class="wikitable"
|-
| Значок || 48px
|}
"""

        body, _, _, tables = clean_article(source)

        self.assertNotRegex(body.casefold(), r"\d\s*px")
        self.assertEqual(len(tables), 1)
        self.assertNotRegex(tables[0]["text"].casefold(), r"\d\s*px")

    def test_image_filename(self) -> None:
        source = """Первый абзац.
Логотип: Example logo.SVG
Второй абзац.

gallery item.jpeg

Третий абзац.
"""

        body, _, _, _ = clean_article(source)

        self.assertNotRegex(body.casefold(), r"\.(?:jpe?g|png|svg)\b")
        self.assertNotIn("Логотип:", body)
        self.assertEqual(
            body,
            "Первый абзац.\nВторой абзац.\n\nТретий абзац.",
        )

    def test_output_links(self) -> None:
        record = {
            "page_id": "123",
            "title": "Статья",
            "text": "{|\n|-\n| A || B\n|}",
            "revision_timestamp": "2026-01-01T00:00:00Z",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            articles = root / "articles.jsonl"
            tables = root / "tables.jsonl"
            source.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

            stats = process_corpus(source, articles, tables)
            table = json.loads(tables.read_text(encoding="utf-8"))

        self.assertEqual(stats["tables_total"], 1)
        self.assertEqual(table["table_id"], "123#table-1")
        self.assertEqual(table["parent_page_id"], "123")
        self.assertEqual(table["parent_title"], "Статья")


if __name__ == "__main__":
    unittest.main()
