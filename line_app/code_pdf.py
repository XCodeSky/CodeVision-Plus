"""Render one user-selected PDF page for local code recognition."""

from contextlib import closing
import math


def render_code_page(path, page_number=None, *, choose_page=None):
    """Return the one-based page number and grayscale pixels, or None on cancellation."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ValueError("PDF 支持需要 pypdfium2，请安装 requirements.txt 中的依赖。") from exc

    try:
        with pdfium.PdfDocument(path) as document:
            count = len(document)
            if count == 0:
                raise ValueError("PDF 没有可读取的页面。")
            if choose_page is not None:
                page_number = choose_page(count)
                if page_number is None:
                    return None
            if not isinstance(page_number, int) or not 1 <= page_number <= count:
                raise ValueError(f"PDF 页码应为 1 到 {count} 之间的整数。")
            with closing(document[page_number - 1]) as page:
                width, height = page.get_size()
                if not all(math.isfinite(value) and value > 0 for value in (width, height)):
                    raise ValueError("PDF 页面尺寸无效。")
                scale = min(2.0, 3200 / max(width, height))
                with closing(page.render(scale=scale)) as bitmap:
                    return page_number, bitmap.to_pil().convert("L")
    except pdfium.PdfiumError as exc:
        raise ValueError(f"无法读取 PDF：{exc}") from exc
