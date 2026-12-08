"""The one error the dashboard API translates into an HTTP status."""


class NotFoundError(LookupError):
    """A run, question, filing or page does not exist, or the corpus is not built yet."""
