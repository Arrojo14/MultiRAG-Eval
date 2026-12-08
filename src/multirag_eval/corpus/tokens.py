"""Count tokens with the o200k tokenizer."""

import tiktoken

ENCODING_NAME = "o200k_base"
_SHRINK_FACTOR = 0.9


class TokenCounter:
    """o200k token counting and token-bounded splitting.

    Args:
        encoding: The tiktoken encoding, `tiktoken.get_encoding(ENCODING_NAME)`.
    """

    def __init__(self, encoding: tiktoken.Encoding) -> None:
        self._encoding = encoding

    def count(self, text: str) -> int:
        """Count the tokens of a text.

        Args:
            text: Any text; special-token strings are counted as plain text.

        Returns:
            The number of o200k tokens.
        """
        return len(self._encoding.encode_ordinary(text))

    def split(self, text: str, max_tokens: int) -> list[str]:
        """Cut a text into consecutive pieces of at most `max_tokens` tokens each.

        Pieces are exact substrings cut at token starts, so joining them gives the text back.

        Args:
            text: The text to cut.
            max_tokens: Token limit of every piece.

        Returns:
            The pieces in order.
        """
        tokens = self._encoding.encode_ordinary(text)
        _, offsets = self._encoding.decode_with_offsets(tokens)
        pieces = []
        start = 0
        while start < len(tokens):
            piece, start = self._take_piece(text, offsets, start, max_tokens)
            pieces.append(piece)
        return pieces

    def _take_piece(
        self, text: str, offsets: list[int], start: int, max_tokens: int
    ) -> tuple[str, int]:
        """Return the longest piece from token `start` whose re-encoding fits the limit."""
        window = max_tokens
        while True:
            end = min(start + window, len(offsets))
            end_char = offsets[end] if end < len(offsets) else len(text)
            piece = text[offsets[start] : end_char]
            # Re-encoding a substring can merge differently at its edges; shrink until it fits.
            if self.count(piece) <= max_tokens or window == 1:
                return piece, end
            window = max(1, int(window * _SHRINK_FACTOR))
