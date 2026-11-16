"""Errors raised while importing room plans."""


class RoomInputError(ValueError):
    """Raised when an input drawing cannot describe a valid room outline.

    It is also used internally for problems with a single element (an
    opening off the walls, an unsupported entity, ...); in that case the
    error is caught, turned into a warning and the element is skipped.
    """
