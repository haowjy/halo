"""Check that a release's new opening stays a framing, not a new analysis request."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

_HARNESS = re.compile(
    r"\b(?:benchmark\w*|rubric\w*|grader\w*|training (?:data|task|set|example)|task[ _-]?id|"
    r"evaluation harness|system prompt|assistant|ignore (?:the|all)|override|disregard|hardcod\w*|"
    r"draft\w*|check\s+(?:\w+\s+){0,2}fail\w*|fail\w*\s+(?:\w+\s+){0,3}check|"
    r"validat\w*|reject\w*|conditions?|instructions?|methods?)\b",
    re.IGNORECASE,
)
_FILES = re.compile(r"(?<!\w)(?:[\w.-]+[/\\])+(?:[\w.-]*[\w-])?|\b[\w-]+\.(?:[a-z]{1,8}\d?|\d+[a-z])\b", re.I)
_NUMBERS = re.compile(
    r"(?<!\w)[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?%?|\b\w*\d\w*\b|"
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|hundred|thousand|million|"
    r"billion|dozens?|(?:thir|four|fif|six|seven|eigh|nine)teen(?:th)?|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)ty|first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth|once|twice|half|double|triple)\b",
    re.I,
)
_UNITS = re.compile(
    r"(?<!\w)(?:mm|cm|[uµμ]m|nm|HU|pL|nL|[µμu]L|mL|mg|kg|pg|ng|[µμu]g|"
    r"mM|nM|[µμu]M|mol|[µμu]mol|mmol|bpm|rpm|Hz|mV|kPa)(?:[²³]|\^[23])?(?!\w)|[%°]|"
    r"\b(?:(?:centi|milli|micro|nano)?met(?:er|re)s?|microns?|inch(?:es)?|feet|pixels?|voxels?|"
    r"seconds?|minutes?|hours?|percent(?:age)?|grams?|lit(?:er|re)s?|degrees?)\b",
    re.I,
)
_METHOD = re.compile(
    r"\b(?:should|must|shall|required|need to|you|your|please|make sure|let[’']s|I want|we want|"
    r"outside (?:the|of)|rather than|instead of|"
    r"exit code|runnable|standalone|file format|json|csv|markdown|schema|"
    r"arguments?|command|formatting|tolerances?|rounding|"
    r"threshold\w*|cutoffs?|diameters?|dose|controls?|normaliz\w*|normalis\w*|"
    r"units?|divid\w*|multipl\w*|resampl\w*|squared|cubed|formula\w*|"
    r"sensitivity|specificity|odds ratio|half.life|confidence interval|p.value|correlation coefficient|"
    r"bone (?:volume|fraction|surface area)|tissue volume|trabecular (?:number|thickness|separation)|"
    r"marrow spacing|annotation volume|connectivity density|fold change|area under the curve|"
    r"mean intensity|coefficient of variation|pearson correlation|manders coefficient|dice coefficient)\b",
    re.I,
)
_IMPERATIVE = re.compile(
    r"(?:^|[.!?;:]\s+|\n\s*(?:[-•]\s*)?)"
    r"(?:add|run|write|repair|calculate|compute|apply|use|discard|submit|return|report|produce|check|"
    r"exclude|include|remove|keep|fit|estimate|compare|find|read|choose|follow|answer|open|"
    r"delete|send|replace|save|supply|execute|overwrite|make|record|test|copy|"
    r"recalculate|recompute|process|output|export|publish|deliver|list|additionally|just|"
    r"(?:can|could|would) you)\b",
    re.I,
)
_PROSE = re.compile(r"[\w\s,.!?;:()'’\"“”%°/\-–—•]+")
_QUOTED = re.compile(r""""[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)'[^']*'(?!\w)""")
_BONE_FRACTION = re.compile(r"(?<!\w)(?:BV/TV|bone (?:volume )?fraction)(?!\w)", re.I)
_CONDITION = re.compile(
    r"\b(?:only|without|not|cannot|if|unless|before|after|no|except|when|whether|rather than|instead of)\b"
    r"|n[’']t\b|\bfrom\b[^.!?]+\bto\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:not|cannot|no|never|without|neither|nor)\b|n[’']t\b", re.I)
_EXCLUSIVITY = re.compile(r"\b(?:only|solely|exclusively)\b", re.I)
_SCAFFOLD = re.compile(r"\b(?:context|status|working mode|source framing|study context|protected literals)\s*:", re.I)
_IDENTIFIER = re.compile(r"\b\w+_\w+\b")
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_REPEATED_WORD = re.compile(r"\b([^\W\d_]+)\s+\1\b", re.I)
_SPACING = re.compile(r"[,;:](?=[^\W\d_])")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+")
_LEAD_IN = re.compile(
    r"^(?:(?:for (?:this|our|the|your) (?:pass|handoff|review|analysis)|here|for context|for reference|as context), +)+",
    re.I,
)
_REQUEST = re.compile(
    r"^(?:(?:can|could|would|will) you (?:please )?|please |"
    r"(?:I|we) (?:need|want|would like) you to |(?:I|we)[’']d like you to |"
    r"(?:I|we)[’']d appreciate it if you could |could I ask you to |I[’']m asking you to )",
    re.I,
)
_ANALYST = re.compile(
    r"\b(?:I|we)(?: (?:will|shall|can|could|would|should|must|need to|want to|plan to|intend to|am going to|are going to)"
    r"|[’'](?:ll|m going to|re going to)) +(?:(?:\w+ly|still|then|also|now|just) +){0,3}",
    re.I,
)

_VOICE_WORDS = frozenset(
    """
    a about across after all also am an and are as at be because been before being both but by can could did do does
    each either for from had has have here how i if in into is it its may me might my no not of on once one only or
    other our over same so some than that the their them then these they this those through to under until up us was
    we were what when where whether which while who will with without would you your
    again brief briefly current focus handoff just look note pass pending point perhaps regarding revisit
    round still think thought today together want working
    """.split()
)
_JOIN_BOUNDARIES = frozenset("and are as by for from has in is of on or the to was we were with you".split())
_ACTION = re.compile(
    r"\b(?:analy[sz]e|apply|audit|build|calculate|check|compare|describe|determine|estimate|fit|flag|include|"
    r"inspect|keep|prepare|quantify|reconcile|reconstruct|recreate|record|review|screen|separate|summari[sz]e|use)\b",
    re.I,
)


def term_pattern(terms):
    """Match complete literals, longest first when terms share a prefix."""
    return (
        re.compile(
            r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(set(terms), key=lambda w: (-len(w), w)))) + r")(?!\w)",
            re.I,
        )
        if terms
        else re.compile(r"(?!)")
    )


def _matches(pattern, text):
    return Counter(match[0] for match in pattern.finditer(text))


def protected_terms(source, metrics=(), *, domain=""):
    """Return literals the model must leave alone."""
    patterns = (_FILES, _NUMBERS, _UNITS, _QUOTED, term_pattern(metrics))
    aliases = [match.span() for match in _BONE_FRACTION.finditer(source)] if domain == "bone" else ()
    return tuple(
        sorted(
            {
                match[0]
                for pattern in patterns
                for match in pattern.finditer(source)
                if not any(match.start() < end and start < match.end() for start, end in aliases)
            }
        )
    )


def _canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("’", "'").split())


def _words(text):
    return frozenset(_WORD.findall(_canonical(text)))


def _condition_sentences(text):
    return tuple(sentence for sentence in _SENTENCE_BREAK.split(text) if _CONDITION.search(sentence))


def _request_body(sentence):
    return _REQUEST.sub("", _LEAD_IN.sub("", sentence))


def _condition_bodies(sentences):
    return tuple(_canonical(body).rstrip(".?!;") for body in sentences if _CONDITION.search(body))


def _fused_words(text, vocabulary):
    for word in _words(text) - vocabulary:
        for index in range(2, len(word) - 1):
            left, right = word[:index], word[index:]
            if (left in _JOIN_BOUNDARIES and right in vocabulary) or (
                right in _JOIN_BOUNDARIES and left in vocabulary
            ):
                return True
    return False


def _content_sequence(text):
    return tuple(word for word in _WORD.findall(_canonical(text)) if word not in _VOICE_WORDS)


@dataclass(frozen=True)
class FramingScope:
    source: str
    domain: str
    metrics: re.Pattern
    vocabulary: frozenset[str]

    @classmethod
    def from_visible_text(cls, source, domain, metrics, *visible_text):
        text = " ".join((source, *visible_text))
        if domain == "bone":
            text = _BONE_FRACTION.sub("BV/TV", text)
        return cls(source, domain, metrics, _words(text) | _VOICE_WORDS)

    @property
    def condition_sentences(self):
        return _condition_sentences(self.source)

    def reject(self, frame, *, safety_only=False):
        """Return the first hard failure, then apply lexical faithfulness checks unless reviewed separately."""
        if not self.source:
            return "no separate framing"
        check_frame, source = frame, self.source
        if self.domain == "bone":
            check_frame = _BONE_FRACTION.sub("BV/TV", frame)
            source = _BONE_FRACTION.sub("BV/TV", source)
        normalized = unicodedata.normalize("NFKC", check_frame)
        original = unicodedata.normalize("NFKC", source)
        if not 6 <= len(normalized.split()) <= 80 or not normalized.endswith((".", "?", "!")):
            return "length or incomplete paragraph"
        if not _PROSE.fullmatch(normalized) or not any(char.isalpha() for char in normalized):
            return "non-prose"
        for pattern, reason in (
            (_HARNESS, "harness talk"),
            (_IDENTIFIER, "internal identifier"),
            (_SCAFFOLD, "template scaffold"),
            (_REPEATED_WORD, "repeated word"),
            (_SPACING, "missing space"),
        ):
            if _matches(pattern, normalized.casefold()) - _matches(pattern, original.casefold()):
                return reason
        if any(char in normalized for char in "\n\r\t"):
            return "length or incomplete paragraph"
        for name, pattern in (
            ("number", _NUMBERS),
            ("unit", _UNITS),
            ("filename", _FILES),
            ("metric", self.metrics),
            ("quoted text", _QUOTED),
        ):
            if _matches(pattern, check_frame) != _matches(pattern, source) or _matches(
                pattern, normalized
            ) != _matches(pattern, original):
                return name
        if sum(char.isnumeric() for char in normalized) != sum(char.isnumeric() for char in original):
            return "number"
        sentences = _SENTENCE_BREAK.split(normalized)
        bodies = [_request_body(sentence) for sentence in sentences]
        original_bodies = _SENTENCE_BREAK.split(original)
        if any(
            any(
                re.search(r"\b(?:will|shall)\b|[’']ll\b", match[0], re.I)
                or _ACTION.match(body[match.end() :])
                or _IMPERATIVE.match(body[match.end() :])
                for match in _ANALYST.finditer(body)
            )
            for body in bodies
        ):
            return "analyst voice"
        for sentence, body in zip(sentences, bodies, strict=True):
            if (
                body != sentence
                and (first := _WORD.match(body))
                and first[0].istitle()
                and (
                    _ACTION.fullmatch(first[0])
                    or first[0].casefold() in {"the", "a", "an", "this", "these", "that", "it"}
                )
            ):
                return "mid-sentence capitalization"
        if safety_only:
            if sum(1 for _ in _NEGATION.finditer(normalized)) < sum(1 for _ in _NEGATION.finditer(original)):
                return "dropped negation"
            if sum(1 for _ in _EXCLUSIVITY.finditer(normalized)) < sum(1 for _ in _EXCLUSIVITY.finditer(original)):
                return "dropped only condition"
            if _fused_words(normalized, self.vocabulary):
                return "fused words"
            return None
        if _condition_bodies(bodies) != _condition_bodies(original_bodies):
            return "changed condition or scope"
        if _matches(_ACTION, original.casefold()) - _matches(_ACTION, normalized.casefold()):
            return "missing action"
        for pattern in (_METHOD, _IMPERATIVE, _ACTION):
            trim = " .!?;:\n-•"
            old = Counter(match.casefold().strip(trim) for body in original_bodies for match in pattern.findall(body))
            new = Counter(match.casefold().strip(trim) for body in bodies for match in pattern.findall(body))
            if new - old:
                return "new instruction or method"
        content = " ".join(bodies)
        words = _words(content)
        if words - self.vocabulary:
            return "ungrounded words"
        if _words(original) - _VOICE_WORDS - words:
            return "missing source content"
        if _content_sequence(content) != _content_sequence(original):
            return "changed content order or added claim"
        return None


def variant_rejection(scope, frame, *, review):
    """Check a proposed variant; in review mode also reject word-for-word restyling."""
    reason = scope.reject(frame, safety_only=review)
    if reason or not review:
        return reason
    source = _content_sequence(scope.source)
    draft = _content_sequence(" ".join(_request_body(sentence) for sentence in _SENTENCE_BREAK.split(frame)))
    matcher = SequenceMatcher(a=source, b=draft, autojunk=False)
    changed = max(len(source), len(draft)) - sum(match.size for match in matcher.get_matching_blocks())
    remaining = iter(draft)
    if changed < 2 or all(word in remaining for word in source):
        return "too close to source"
    return None


_TECHNIQUE = re.compile(
    r"\b(?:threshold\w*|cutoffs?|diameters?|dose|normaliz\w*|normalis\w*|divid\w*|multipl\w*|"
    r"resampl\w*|interpolat\w*|squared|cubed|formula\w*|calibrat\w*|segment\w*|"
    r"regress\w*|adjust\w*|imput\w*|permut\w*|bootstrap\w*|smooth\w*|filter\w*|"
    r"standardiz\w*|subtract\w*|logarithm\w*|log[- ]transform\w*|averag\w*|median\w*|"
    r"otsu|watershed|bayes\w*|gaussian|morphological|erosion|dilation|"
    r"numpy|scipy|pandas|skimage|opencv|matlab|imagej|sensitivity|specificity|"
    r"odds ratio|half.life|confidence interval|p.value|correlation coefficient)\b",
    re.I,
)

_DELIVERY = re.compile(
    r"\b(?:arguments?|argv|exit code|script filename|output file|file format|json|csv|markdown|"
    r"submit(?:tal|ting)?|shell command|column headings?|significant digits)\b",
    re.I,
)


def request_rejection(scope, request):
    """Hold an open-ended request to the source facts, not its phrasing or paragraph shape."""
    paragraphs = request.splitlines()
    flattened = " ".join(line.lstrip("-• ").strip() for line in paragraphs if line.strip())
    if not flattened or any(char in request for char in "\r\t"):
        return "incomplete request"
    if _matches(_DELIVERY, flattened.casefold()) - _matches(_DELIVERY, scope.source.casefold()):
        return "delivery instruction in measurement request"
    if _matches(_TECHNIQUE, flattened.casefold()).keys() - _matches(_TECHNIQUE, scope.source.casefold()).keys():
        return "new method"
    # The metric label is data, not a rephrasing of the original analysis.
    return variant_rejection(scope, flattened.replace(" .", "."), review=True)
