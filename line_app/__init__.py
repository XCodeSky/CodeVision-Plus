"""Recognition of handwritten rows, printed text and code screenshots."""


def recognize_line(image, mode, *, model=None, characters=None, font=None):
    if mode == "handwritten":
        from .handwritten import recognize_handwritten

        return recognize_handwritten(image, model=model, characters=characters)
    if mode == "printed":
        from .printed import recognize_printed

        return recognize_printed(image, font=font)
    if mode == "code":
        from .code import recognize_code

        return recognize_code(image, font=font)
    raise ValueError(f"Unsupported recognition mode: {mode}")

