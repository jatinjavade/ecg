"""Safe PDF loading, vector-vs-raster detection, and high-DPI page rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf as fitz

from app.config import DEFAULT_CONFIG


@dataclass
class LoadedPage:
    page_number: int
    image_bgr: np.ndarray
    embedded_text: str
    is_vector_native: bool
    pdf_width_pts: float
    pdf_height_pts: float
    dpi_rendered: int


def _validate_pdf_bytes(pdf_bytes: bytes) -> None:
    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("Invalid file signature: expected a PDF document.")
    if len(pdf_bytes) > DEFAULT_CONFIG.max_pdf_bytes:
        raise ValueError(
            f"PDF exceeds maximum allowed size ({DEFAULT_CONFIG.max_pdf_bytes // (1024*1024)} MB)."
        )


def load_pdf_pages(
    pdf_source: str | Path | bytes,
    render_dpi: int = DEFAULT_CONFIG.default_render_dpi,
    max_pages: int = DEFAULT_CONFIG.max_pdf_pages,
    page_indices: list[int] | None = None,
) -> list[LoadedPage]:
    """Load PDF safely, inspect vector vs raster structure, and render pages to BGR images."""
    if isinstance(pdf_source, (str, Path)):
        raw_bytes = Path(pdf_source).read_bytes()
    else:
        raw_bytes = pdf_source

    _validate_pdf_bytes(raw_bytes)

    doc = fitz.open(stream=raw_bytes, filetype="pdf")
    try:
        if doc.page_count > max_pages and page_indices is None:
            raise ValueError(f"PDF has {doc.page_count} pages, exceeding cap of {max_pages}.")

        indices = page_indices if page_indices is not None else list(range(doc.page_count))
        loaded: list[LoadedPage] = []

        for idx in indices:
            if idx < 0 or idx >= doc.page_count:
                continue
            page = doc.load_page(idx)
            rect = page.rect
            embedded_text = (page.get_text("text") or "").strip()
            drawings = page.get_drawings()
            images = page.get_images(full=True)

            # Vector-native if substantial vector paths exist without full-page scan image
            is_vector_native = len(drawings) >= 150 and len(images) == 0

            # Avoid supersizing huge already-rasterized PDFs (e.g. 2472x3464 pt scans)
            max_pt = max(rect.width, rect.height)
            if max_pt > 1400:
                scale = min(2.0, 2600.0 / max_pt)
                eff_dpi = int(round(72 * scale))
            else:
                scale = render_dpi / 72.0
                eff_dpi = render_dpi

            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            loaded.append(
                LoadedPage(
                    page_number=idx + 1,
                    image_bgr=img_bgr,
                    embedded_text=embedded_text,
                    is_vector_native=is_vector_native,
                    pdf_width_pts=float(rect.width),
                    pdf_height_pts=float(rect.height),
                    dpi_rendered=eff_dpi,
                )
            )
        return loaded
    finally:
        doc.close()
