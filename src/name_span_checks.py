"""Check candidate boundaries against the unmodified source."""
import re


ATTACHED_PARENS = re.compile(r'(?<=\w)\([^()\r\n]*\)')
INFLECTED_FIELD = re.compile(r'\b\w+\([a-z]{1,2}\)(?=[ \t]*:)')
def name_span_issue(source, start, end):
    for group in ATTACHED_PARENS.finditer(source):
        if group.start() < start < group.end() or group.start() < end < group.end():
            return 'partial_attached_parenthetical'
    for label in INFLECTED_FIELD.finditer(source):
        if label.start() <= start < end <= label.end():
            return 'inflected_field_label'
    return ''
