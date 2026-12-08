"""Преобразование Wikitext русской Wikipedia в корпус для индексации."""

from __future__ import annotations

import argparse
import html
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import mwparserfromhell
from mwparserfromhell.nodes import (
    Argument,
    Comment,
    ExternalLink,
    Heading,
    HTMLEntity,
    Tag,
    Template,
    Text,
    Wikilink,
)
from mwparserfromhell.wikicode import Wikicode


DEFAULT_INPUT = Path("data/raw/articles/articles_raw_1000.jsonl")
DEFAULT_OUTPUT = Path("data/processed/articles_cleaned.jsonl")
DEFAULT_TABLES_OUTPUT = Path("data/processed/tables_cleaned.jsonl")
DEFAULT_STATS = Path("reports/cleaning_stats.json")
REQUIRED_FIELDS = ("page_id", "title", "text", "revision_timestamp")

DROP_SECTION_NAMES = {
    "примечания",
    "ссылки",
    "внешние ссылки",
    "источники",
}

CITATION_TEMPLATES = {
    "citation",
    "книга",
    "статья",
    "публикация",
    "cite web",
    "cite news",
    "cite book",
    "cite journal",
    "cite conference",
    "cite episode",
    "cite map",
    "cite press release",
    "sfn",
    "sfn0",
    "sfnm",
    "harv",
    "harvnb",
    "ref",
    "ref label",
    "wayback",
    "webarchive",
    "недоступная ссылка",
}

DROP_TEMPLATE_EXACT = {
    "примечания",
    "references",
    "reflist",
    "внешние ссылки",
    "authority control",
    "нормативный контроль",
    "stub",
    "нет источников",
    "нет аи",
    "rq",
    "rq/isolated",
    "изолированная статья",
    "orphan",
    "cleanup",
    "wikify",
    "unreferenced",
    "неоднозначность",
    "значения",
    "значения2",
    "значения3",
    "значения4",
    "однофамильцы",
    "другие значения",
    "другие значения термина",
    "coord",
    "coord-simple",
    "карточка портала",
}

DROP_TEMPLATE_PARTS = (
    "-stub",
    " навигация",
    "навигационная таблица",
    "категория:",
)

INLINE_TEMPLATE_NAMES = {
    "nobr",
    "nowrap",
    "small",
    "big",
    "strong",
    "em",
    "comment",
    "комментарий",
    "уточнение",
    "text",
    "текст",
    "цитата",
    "quote",
    "начало цитаты",
    "конец цитаты",
    "lang",
}

FIRST_VALUE_TEMPLATES = {
    "iw",
    "нп",
    "нп3",
    "нп5",
    "не переведено",
    "nts",
    "num",
    "formatnum:",
    "число",
    "число2",
    "число3",
}

DROP_TAGS = {"ref", "references", "gallery", "noinclude", "timeline", "table"}
BLOCK_TAGS = {"blockquote", "center", "div", "poem", "tr", "caption"}
LIST_TAGS = {"li", "dt", "dd"}

TECHNICAL_INFOBOX_KEYS = re.compile(
    r"(?:изображ|image|фото|герб|флаг|карта|map|ширин|размер|size|цвет|color|"
    r"style|стиль|align|вырав|colspan|rowspan|lat_|lon_|coord|координат|scale|файл|"
    r"\blat\b|\blon\b|в таблице|nocat|категор|archive|url|ссылк|сайт|шаблон|"
    r"викисклад|commons|обложк)",
    re.IGNORECASE,
)
URL_RE = re.compile(r"(?i)\b(?:https?://|ftp://|//)\S+")
PIXEL_SIZE_RE = re.compile(
    r"(?i)(?<![\w.])(?:\d+(?:[.,]\d+)?\s*[xх×]\s*)?\d+(?:[.,]\d+)?\s*px\b"
)
IMAGE_FILENAME_LINE_RE = re.compile(
    r"(?im)^.*\.(?:jpe?g|png|svg)\b[^\n]*(?:\n|$)"
)
MAGIC_WORD_RE = re.compile(r"__[A-ZА-ЯЁ][A-ZА-ЯЁ0-9_]*__")
RESIDUAL_MARKUP = {
    # Ограничиваем имя шаблона, чтобы не принять TeX-группировку ``{{a_{n}}}`` за шаблон.
    "templates": re.compile(
        r"(?<!\{)\{\{\s*[A-ZА-ЯЁa-zа-яё][A-ZА-ЯЁa-zа-яё0-9 .:/-]{0,80}(?:\||}})"
    ),
    "wikilinks": re.compile(r"\[\[|\]\]"),
    "references": re.compile(r"<\s*/?\s*ref\b", re.IGNORECASE),
    "wiki_tables": re.compile(r"(?m)^\s*(?:\{\||\|\})"),
    "html_comments": re.compile(r"<!--|-->"),
    "categories": re.compile(r"\[\[\s*Категория\s*:", re.IGNORECASE),
    "files": re.compile(r"\[\[\s*(?:Файл|Изображение)\s*:", re.IGNORECASE),
    "pixel_sizes": PIXEL_SIZE_RE,
    "image_filenames": re.compile(r"(?i)\.(?:jpe?g|png|svg)\b"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Исходный JSONL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Корпус статей")
    parser.add_argument(
        "--tables-output",
        type=Path,
        default=DEFAULT_TABLES_OUTPUT,
        help="Корпус извлечённых таблиц",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=DEFAULT_STATS,
        help="Статистика очистки",
    )
    return parser.parse_args()


def normalized_name(value: Any) -> str:
    return re.sub(r"[\s_]+", " ", str(value)).strip().casefold()


def positional_values(template: Template) -> list[str]:
    values: list[str] = []
    for parameter in template.params:
        name = str(parameter.name).strip()
        if not parameter.showkey or name.isdigit():
            value = render_code(parameter.value).strip()
            if value and value not in values:
                values.append(value)
    return values


def selected_named_value(template: Template, names: Iterable[str]) -> str:
    wanted = {name.casefold() for name in names}
    for parameter in template.params:
        if normalized_name(parameter.name) in wanted:
            value = render_code(parameter.value).strip()
            if value:
                return value
    return ""


def is_citation_template(name: str) -> bool:
    return name in CITATION_TEMPLATES or name.startswith("cite ")


def should_drop_template(name: str) -> bool:
    return (
        is_citation_template(name)
        or name in DROP_TEMPLATE_EXACT
        or any(part in name for part in DROP_TEMPLATE_PARTS)
    )


def render_template(template: Template) -> str:
    name = normalized_name(template.name)
    if should_drop_template(name):
        return ""
    if name in {"!", "pipe"}:
        return "|"
    if name in {"=", "equals"}:
        return "="
    if name in {"nbsp", "nbs", "spaces"}:
        return " "
    if name in {"br", "break"}:
        return "\n"
    if name in {"mdash", "—"}:
        return "—"
    if name in {"ndash", "–"}:
        return "–"

    values = positional_values(template)
    if name.startswith("lang-") or name in INLINE_TEMPLATE_NAMES:
        return " ".join(values[:3])
    if name in FIRST_VALUE_TEMPLATES:
        return values[0] if values else ""
    if name in {"main", "основная статья"}:
        return "Основная статья: " + ", ".join(values)
    if name in {"seealso", "см. также", "см также"}:
        return "См. также: " + ", ".join(values)
    if name.startswith("флаг "):
        return str(template.name).strip()[5:].strip()
    if name in {
        "флаг",
        "flag",
        "flagicon",
        "flagcountry",
        "флагификация",
        "спортсменои флаг",
    }:
        return values[0] if values else ""
    if name in {"quote box", "цитата2", "цитата3"}:
        return selected_named_value(template, ("quote", "цитата", "text", "текст")) or " ".join(values)
    if name in {"дата", "date", "год", "возраст", "oldstyledate", "birth date", "death date"}:
        return ".".join(values)

    # Неизвестные шаблоны часто используются для оформления. Позиционные значения
    # обычно полезнее именованных, которые в сносках и навигации содержат много шума.
    return " ".join(values)


def render_wikilink(link: Wikilink) -> str:
    target = str(link.title).strip()
    namespace = target.split(":", 1)[0].strip().casefold() if ":" in target else ""
    if namespace in {
        "категория",
        "category",
        "файл",
        "file",
        "изображение",
        "image",
        "шаблон",
        "template",
    }:
        return ""
    if namespace and len(namespace) in {2, 3} and namespace.isalpha():
        return ""  # Межъязыковая ссылка.
    label = render_code(link.text).strip() if link.text is not None else target
    return label


def render_external_link(link: ExternalLink) -> str:
    if link.title is None:
        return ""
    return render_code(link.title).strip()


def render_tag(tag: Tag) -> str:
    name = str(tag.tag).strip().casefold()
    if name in DROP_TAGS:
        return ""
    if name == "br":
        return "\n"
    content = render_code(tag.contents) if tag.contents is not None else ""
    if name in LIST_TAGS:
        return f"\n- {content}\n"
    if name in {"td", "th"}:
        return f" | {content}"
    if name in BLOCK_TAGS:
        return f"\n{content}\n"
    return content


def render_node(node: Any) -> str:
    if isinstance(node, Text):
        return str(node)
    if isinstance(node, Comment):
        return ""
    if isinstance(node, Heading):
        title = render_code(node.title).strip()
        level = max(2, min(6, int(node.level)))
        return f"\n{'#' * level} {title}\n" if title else "\n"
    if isinstance(node, Wikilink):
        return render_wikilink(node)
    if isinstance(node, ExternalLink):
        return render_external_link(node)
    if isinstance(node, Template):
        return render_template(node)
    if isinstance(node, Tag):
        return render_tag(node)
    if isinstance(node, HTMLEntity):
        try:
            return node.normalize()
        except ValueError:
            return html.unescape(str(node))
    if isinstance(node, Argument):
        if node.default is not None:
            return render_code(node.default)
        return ""
    return str(node)


def render_code(code: Wikicode | None) -> str:
    if code is None:
        return ""
    return "".join(render_node(node) for node in code.nodes)


def remove_reference_sections(code: Wikicode) -> Wikicode:
    """Удалить ссылочные разделы вместе с их подразделами."""
    output: list[Any] = []
    dropped_level: int | None = None
    for node in code.nodes:
        if isinstance(node, Heading):
            level = int(node.level)
            name = normalized_name(re.sub(r"'{2,5}", "", str(node.title)))
            if dropped_level is not None and level <= dropped_level:
                dropped_level = None
            if dropped_level is None and name in DROP_SECTION_NAMES:
                dropped_level = level
                continue
        if dropped_level is None:
            output.append(node)
    return Wikicode(output)


def clean_table_markup(text: str) -> str:
    output: list[str] = []
    in_table = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("{|"):
            in_table = True
            output.append("")
            continue
        if in_table and stripped.startswith("|}"):
            in_table = False
            output.append("")
            continue
        if in_table and stripped.startswith("|-"):
            output.append("")
            continue
        if in_table and stripped.startswith(("|+", "!", "|")):
            marker = stripped[0]
            content = stripped[2:] if stripped.startswith("|+") else stripped[1:]
            separator = "!!" if marker == "!" else "||"
            cells = []
            for cell in content.split(separator):
                cell = cell.strip()
                if "|" in cell and re.search(r"\b(?:style|class|align|scope|rowspan|colspan)\s*=", cell, re.I):
                    cell = cell.rsplit("|", 1)[-1].strip()
                if cell:
                    cells.append(cell)
            if cells:
                output.append(" | ".join(cells))
            continue
        output.append(line)
    return "\n".join(output)


def normalize_output(text: str) -> str:
    text = re.sub(
        r"<\s*ref\b[^>]*>.*?<\s*/\s*ref\s*>", "", text, flags=re.IGNORECASE | re.DOTALL
    )
    text = re.sub(r"<\s*ref\b[^>]*/\s*>", "", text, flags=re.IGNORECASE)
    text = clean_table_markup(text)
    text = html.unescape(text).replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"{{\s*nbsp\s*}}", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\|}\s*(?=\n|$)", "", text)
    text = re.sub(r"\s+\|-\s+", "\n", text)
    text = MAGIC_WORD_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = IMAGE_FILENAME_LINE_RE.sub("", text)
    text = PIXEL_SIZE_RE.sub("", text)
    text = re.sub(r"'{2,5}", "", text)
    text = re.sub(r"(?m)^\s*\*+\s*", "- ", text)
    text = re.sub(r"(?m)^\s*#(?!#)\s*", "- ", text)
    text = re.sub(r"(?m)^\s*[;:]\s*", "", text)
    text = re.sub(r"[\t\r\f\v]+", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"[ ]+\n", "\n", text)
    text = re.sub(r"\n[ ]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?m)^-\n(?=\S)", "- ", text)
    text = re.sub(r"(?m)^\s*[|!]+\s*$", "", text)
    return text.strip(" \n|-;")


def extract_tables(code: Wikicode) -> list[dict[str, str]]:
    """Извлечь конечные Wiki-таблицы как отдельные индексируемые тексты."""
    table_nodes = [
        tag for tag in code.filter_tags(recursive=True)
        if str(tag.tag).strip().casefold() == "table"
    ]

    tables: list[dict[str, str]] = []
    for table in table_nodes:
        nested_tables = [] if table.contents is None else [
            tag for tag in table.contents.filter_tags(recursive=True)
            if str(tag.tag).strip().casefold() == "table"
        ]
        # Таблица для вёрстки может объединять несколько содержательных таблиц.
        # Сохраняем вложенные таблицы, а внешний контейнер не дублируем.
        if nested_tables:
            continue
        raw_contents = str(table.contents or "")
        caption_match = re.search(r"(?m)^\s*\|\+\s*(.+?)\s*$", raw_contents)
        caption = ""
        if caption_match:
            caption_code = mwparserfromhell.parse(caption_match.group(1), skip_style_tags=True)
            caption = normalize_output(render_code(caption_code))
        rendered_contents = render_code(table.contents)
        text = normalize_output(f"{{|\n{rendered_contents}\n|}}")
        if text:
            tables.append({"caption": caption, "text": text})
    return tables


def extract_categories(code: Wikicode) -> list[str]:
    categories: list[str] = []
    for link in code.filter_wikilinks(recursive=True):
        target = str(link.title).strip()
        if ":" not in target:
            continue
        namespace, value = target.split(":", 1)
        if namespace.strip().casefold() not in {"категория", "category"}:
            continue
        category = value.split("|", 1)[0].strip()
        if category and category not in categories:
            categories.append(category)
    return categories


def extract_infobox(code: Wikicode) -> list[tuple[str, str]]:
    """Извлечь полезные именованные поля из начального инфобокса."""
    fields: list[tuple[str, str]] = []
    for node in code.nodes:
        if isinstance(node, Text):
            visible = re.sub(r"[\s']+", "", str(node))
            if len(visible) >= 20:
                break
            continue
        if isinstance(node, Heading):
            break
        if isinstance(node, Wikilink):
            continue
        if not isinstance(node, Template):
            continue
        name = normalized_name(node.name)
        if should_drop_template(name) or name.startswith("lang-"):
            continue
        named = [parameter for parameter in node.params if parameter.showkey and not str(parameter.name).strip().isdigit()]
        if len(named) < 4:
            continue
        for parameter in named:
            label = re.sub(r"[\s_]+", " ", str(parameter.name)).strip(" :")
            if not label or TECHNICAL_INFOBOX_KEYS.search(label):
                continue
            value = normalize_output(render_code(parameter.value))
            value = re.sub(r"\s*\n\s*", "; ", value).strip(" ;|-")
            if not value or len(value) > 400 or value in {"—", "?"}:
                continue
            item = (label[:1].upper() + label[1:], value)
            if item not in fields:
                fields.append(item)
            if len(fields) >= 40:
                return fields
    return fields


def clean_article(raw_text: str) -> tuple[str, list[str], list[str], list[dict[str, str]]]:
    full_code = mwparserfromhell.parse(raw_text, skip_style_tags=True)
    categories = extract_categories(full_code)
    infobox = extract_infobox(full_code)
    tables = extract_tables(full_code)
    content_code = remove_reference_sections(full_code)
    body = normalize_output(render_code(content_code))
    if infobox:
        facts = "\n".join(f"{label}: {value}" for label, value in infobox)
        body = f"## Основные сведения\n{facts}\n\n{body}".strip()
    sections = []
    for match in re.finditer(r"(?m)^#{2,6}\s+(.+?)\s*$", body):
        heading = match.group(1).strip()
        if heading and heading not in sections:
            sections.append(heading)
    return body, categories, sections, tables


def describe_ratios(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("min", "p05", "median", "p95", "max", "mean")}
    ordered = sorted(values)

    def percentile(probability: float) -> float:
        index = round((len(ordered) - 1) * probability)
        return ordered[index]

    return {
        "min": round(ordered[0], 4),
        "p05": round(percentile(0.05), 4),
        "median": round(percentile(0.50), 4),
        "p95": round(percentile(0.95), 4),
        "max": round(ordered[-1], 4),
        "mean": round(sum(ordered) / len(ordered), 4),
    }


def parse_record(line: str, line_number: int) -> dict[str, str]:
    """Разобрать строку JSONL и проверить обязательные поля."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(f"Некорректный JSON в строке {line_number}: {error}") from error

    if not isinstance(record, dict):
        raise ValueError(f"Строка {line_number} не содержит JSON-объект")

    missing_fields = [field for field in REQUIRED_FIELDS if field not in record]
    if missing_fields:
        raise ValueError(
            f"В строке {line_number} отсутствуют поля: {', '.join(missing_fields)}"
        )

    non_string_fields = [
        field for field in REQUIRED_FIELDS if not isinstance(record[field], str)
    ]
    if non_string_fields:
        raise ValueError(
            f"В строке {line_number} поля имеют нестроковый тип: "
            f"{', '.join(non_string_fields)}"
        )

    return record


def process_corpus(
    input_path: Path, output_path: Path, tables_output_path: Path
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tables_output_path.parent.mkdir(parents=True, exist_ok=True)
    records = 0
    page_ids: set[str] = set()
    empty_texts: list[str] = []
    char_ratios: list[float] = []
    word_ratios: list[float] = []
    residual_counts: Counter[str] = Counter()
    total_input_chars = total_output_chars = 0
    total_categories = total_sections = 0
    total_tables = 0

    with input_path.open("r", encoding="utf-8-sig") as source, tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=output_path.parent, delete=False
    ) as temporary, tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=tables_output_path.parent, delete=False
    ) as tables_temporary:
        temporary_path = Path(temporary.name)
        tables_temporary_path = Path(tables_temporary.name)
        try:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = parse_record(line, line_number)
                page_id = record["page_id"]
                if page_id in page_ids:
                    raise ValueError(f"Повторный page_id в строке {line_number}: {page_id}")
                page_ids.add(page_id)

                cleaned_text, categories, sections, tables = clean_article(record["text"])
                output_record = {
                    "page_id": page_id,
                    "title": record["title"],
                    "text": cleaned_text,
                    "revision_timestamp": record["revision_timestamp"],
                    "categories": categories,
                    "sections": sections,
                }
                temporary.write(json.dumps(output_record, ensure_ascii=False) + "\n")
                for table_index, table in enumerate(tables, start=1):
                    table_record = {
                        "table_id": f"{page_id}#table-{table_index}",
                        "parent_page_id": page_id,
                        "parent_title": record["title"],
                        "table_index": table_index,
                        "caption": table["caption"],
                        "text": table["text"],
                        "revision_timestamp": record["revision_timestamp"],
                    }
                    tables_temporary.write(json.dumps(table_record, ensure_ascii=False) + "\n")
                total_tables += len(tables)

                records += 1
                input_chars = len(record["text"])
                output_chars = len(cleaned_text)
                input_words = len(re.findall(r"\w+", record["text"], re.UNICODE))
                output_words = len(re.findall(r"\w+", cleaned_text, re.UNICODE))
                total_input_chars += input_chars
                total_output_chars += output_chars
                char_ratios.append(output_chars / input_chars if input_chars else 0.0)
                word_ratios.append(output_words / input_words if input_words else 0.0)
                total_categories += len(categories)
                total_sections += len(sections)
                if not cleaned_text:
                    empty_texts.append(page_id)
                for name, pattern in RESIDUAL_MARKUP.items():
                    residual_counts[name] += len(pattern.findall(cleaned_text))
        except Exception:
            # Windows не позволяет удалить открытый временный файл.
            temporary.close()
            tables_temporary.close()
            temporary_path.unlink(missing_ok=True)
            tables_temporary_path.unlink(missing_ok=True)
            raise

    temporary_path.replace(output_path)
    tables_temporary_path.replace(tables_output_path)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "tables_output": str(tables_output_path),
        "records": records,
        "unique_page_ids": len(page_ids),
        "empty_texts": empty_texts,
        "total_input_chars": total_input_chars,
        "total_output_chars": total_output_chars,
        "character_retention": describe_ratios(char_ratios),
        "word_retention": describe_ratios(word_ratios),
        "categories_total": total_categories,
        "sections_total": total_sections,
        "tables_total": total_tables,
        "residual_markup_occurrences": dict(residual_counts),
    }


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Входной файл не найден: {args.input}")
    if args.input.resolve() == args.output.resolve():
        raise SystemExit("Пути входного файла и корпуса статей должны различаться")
    resolved_paths = {args.input.resolve(), args.output.resolve(), args.tables_output.resolve()}
    if len(resolved_paths) != 3:
        raise SystemExit("Пути входного файла, корпуса статей и корпуса таблиц должны различаться")
    stats = process_corpus(args.input, args.output, args.tables_output)
    args.stats_output.parent.mkdir(parents=True, exist_ok=True)
    args.stats_output.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Обработано статей: {stats['records']}")
    print(f"Корпус статей: {args.output}")
    print(f"Корпус таблиц: {args.tables_output}")
    print(f"Статистика: {args.stats_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
