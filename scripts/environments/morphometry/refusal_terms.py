"""Phrase patterns that refusal reasons in several measurement domains share."""

# A zero reading: "0" or "0.0", never the leading digit of 0.5.
ZERO = r"(?:zero|0(?:\.0+)?)(?!\w|\.\d)"
