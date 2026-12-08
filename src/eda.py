"""Исследовательский анализ корпуса Wikipedia в формате JSONL.

Скрипт использует только стандартную библиотеку, не изменяет исходные данные
и сохраняет результат анализа в JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_INPUT = Path("data/raw/articles/articles_raw_1000.jsonl")
DEFAULT_JSON_OUTPUT = Path("reports/eda_stats.json")
EXPECTED_FIELDS = ("page_id", "title", "text", "revision_timestamp")

WORD_RE = re.compile(r"\w+", re.UNICODE)
HEADING_RE = re.compile(r"(?m)^\s*(={2,6})\s*(.*?)\s*\1\s*$")
TEMPLATE_NAME_RE = re.compile(r"{{\s*([^{}|\n]+)")
CATEGORY_RE = re.compile(r"\[\[\s*Категория\s*:\s*([^\]|]+)", re.IGNORECASE)

MARKUP_PATTERNS = {
    "template_openings": re.compile(r"{{"),
    "internal_links": re.compile(r"\[\[(?!\s*(?:Категория|Файл|Изображение)\s*:)", re.IGNORECASE),
    "external_links": re.compile(r"\[(?:https?:)?//[^\]\n]+\]", re.IGNORECASE),
    "references": re.compile(r"<ref\b", re.IGNORECASE),
    "html_comments": re.compile(r"<!--"),
    "html_tags": re.compile(r"</?[a-z][^>]*>", re.IGNORECASE),
    "wiki_tables": re.compile(r"(?m)^\s*{\|"),
    "files": re.compile(r"\[\[\s*(?:Файл|Изображение)\s*:", re.IGNORECASE),
    "categories": re.compile(r"\[\[\s*Категория\s*:", re.IGNORECASE),
    "list_items": re.compile(r"(?m)^\s*[*#;:]"),
    "magic_words": re.compile(r"__[A-ZА-ЯЁ][A-ZА-ЯЁ0-9_]*__"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Выполнить EDA исходного корпуса Wikipedia в формате JSONL."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Путь к JSONL")
    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
        help="Путь для JSON-отчёта",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Количество наиболее частых значений",
    )
    args = parser.parse_args()
    if args.top_n < 1:
        parser.error("--top-n должен быть не меньше 1")
    return args


def quantile(sorted_values: Sequence[int], probability: float) -> float | int | None:
    """Вычислить квантиль с линейной интерполяцией для отсортированной выборки."""
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    value = sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (
        position - lower
    )
    return round(value, 2)


def describe(values: Iterable[int]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    if not ordered:
        return {key: None for key in ("min", "p25", "median", "p75", "p95", "max", "mean")}
    return {
        "min": ordered[0],
        "p25": quantile(ordered, 0.25),
        "median": quantile(ordered, 0.50),
        "p75": quantile(ordered, 0.75),
        "p95": quantile(ordered, 0.95),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 2),
    }


def parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def top_items(counter: Counter[str], limit: int) -> list[dict[str, Any]]:
    return [{"value": value, "count": count} for value, count in counter.most_common(limit)]


def analyze(input_path: Path, top_n: int) -> dict[str, Any]:
    field_presence: Counter[str] = Counter()
    field_nulls: Counter[str] = Counter()
    field_types: dict[str, Counter[str]] = defaultdict(Counter)
    extra_fields: Counter[str] = Counter()
    page_ids: Counter[str] = Counter()
    titles: Counter[str] = Counter()
    texts: Counter[str] = Counter()
    lengths: dict[str, list[int]] = defaultdict(list)
    markup_occurrences: Counter[str] = Counter()
    articles_with_markup: Counter[str] = Counter()
    templates: Counter[str] = Counter()
    categories: Counter[str] = Counter()
    headings: Counter[str] = Counter()
    heading_levels: Counter[str] = Counter()
    timestamps: list[datetime] = []
    invalid_timestamp_examples: list[dict[str, Any]] = []
    malformed_examples: list[dict[str, Any]] = []
    records = 0
    malformed_lines = 0
    blank_lines = 0

    with input_path.open("r", encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                blank_lines += 1
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                malformed_lines += 1
                if len(malformed_examples) < 10:
                    malformed_examples.append(
                        {"line": line_number, "error": str(error), "preview": line[:160].rstrip()}
                    )
                continue
            if not isinstance(record, dict):
                malformed_lines += 1
                if len(malformed_examples) < 10:
                    malformed_examples.append(
                        {"line": line_number, "error": "JSON value is not an object"}
                    )
                continue

            records += 1
            for field in EXPECTED_FIELDS:
                if field in record:
                    field_presence[field] += 1
                    value = record[field]
                    field_types[field][type(value).__name__] += 1
                    if value is None or value == "":
                        field_nulls[field] += 1
            for field in set(record) - set(EXPECTED_FIELDS):
                extra_fields[field] += 1

            page_id = record.get("page_id")
            title = record.get("title")
            text = record.get("text")
            if page_id is not None:
                page_ids[str(page_id)] += 1
            if isinstance(title, str):
                titles[title] += 1
                lengths["title_chars"].append(len(title))
            if isinstance(text, str):
                texts[text] += 1
                lengths["text_chars"].append(len(text))
                lengths["text_words"].append(len(WORD_RE.findall(text)))
                lengths["text_lines"].append(len(text.splitlines()))
                article_headings = list(HEADING_RE.finditer(text))
                lengths["sections"].append(len(article_headings))
                for match in article_headings:
                    heading_levels[str(len(match.group(1)))] += 1
                    normalized = re.sub(r"\s+", " ", match.group(2)).strip()
                    if normalized:
                        headings[normalized] += 1
                for name in TEMPLATE_NAME_RE.findall(text):
                    normalized = re.sub(r"\s+", " ", name).strip()
                    if normalized:
                        templates[normalized] += 1
                for category in CATEGORY_RE.findall(text):
                    normalized = re.sub(r"\s+", " ", category).strip()
                    if normalized:
                        categories[normalized] += 1
                for name, pattern in MARKUP_PATTERNS.items():
                    count = len(pattern.findall(text))
                    markup_occurrences[name] += count
                    if count:
                        articles_with_markup[name] += 1

            timestamp = parse_timestamp(record.get("revision_timestamp"))
            if timestamp is not None:
                timestamps.append(timestamp)
            elif len(invalid_timestamp_examples) < 10:
                invalid_timestamp_examples.append(
                    {"line": line_number, "value": record.get("revision_timestamp")}
                )

    duplicate_page_ids = {key: count for key, count in page_ids.items() if count > 1}
    duplicate_titles = {key: count for key, count in titles.items() if count > 1}
    duplicate_text_groups = [count for count in texts.values() if count > 1]
    return {
        "source": str(input_path),
        "records": records,
        "file_quality": {
            "blank_lines": blank_lines,
            "malformed_lines": malformed_lines,
            "malformed_examples": malformed_examples,
        },
        "schema": {
            "expected_fields": list(EXPECTED_FIELDS),
            "present": dict(field_presence),
            "missing": {field: records - field_presence[field] for field in EXPECTED_FIELDS},
            "null_or_empty": dict(field_nulls),
            "types": {field: dict(counts) for field, counts in field_types.items()},
            "extra_fields": dict(extra_fields),
        },
        "duplicates": {
            "duplicate_page_id_values": len(duplicate_page_ids),
            "duplicate_page_id_records": sum(duplicate_page_ids.values()),
            "duplicate_title_values": len(duplicate_titles),
            "duplicate_title_records": sum(duplicate_titles.values()),
            "duplicate_text_groups": len(duplicate_text_groups),
            "duplicate_text_records": sum(duplicate_text_groups),
            "page_id_examples": dict(list(duplicate_page_ids.items())[:top_n]),
            "title_examples": dict(list(duplicate_titles.items())[:top_n]),
        },
        "lengths": {name: describe(values) for name, values in lengths.items()},
        "revision_timestamps": {
            "valid": len(timestamps),
            "invalid_or_missing": records - len(timestamps),
            "min": min(timestamps).isoformat() if timestamps else None,
            "max": max(timestamps).isoformat() if timestamps else None,
            "invalid_examples": invalid_timestamp_examples,
        },
        "wikitext": {
            "occurrences": dict(markup_occurrences),
            "articles_with_feature": dict(articles_with_markup),
            "heading_levels": dict(sorted(heading_levels.items())),
            "top_templates": top_items(templates, top_n),
            "top_categories": top_items(categories, top_n),
            "top_headings": top_items(headings, top_n),
        },
    }


def write_json_report(stats: dict[str, Any], json_path: Path) -> None:
    """Сохранить статистику EDA в читаемом JSON."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Входной файл не найден: {args.input}")
    stats = analyze(args.input, args.top_n)
    write_json_report(stats, args.json_output)
    print(f"Проанализировано записей: {stats['records']}")
    print(f"JSON-отчёт: {args.json_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
