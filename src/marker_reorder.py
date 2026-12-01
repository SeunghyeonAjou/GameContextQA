import re

TAG_RE = re.compile(r'^(/)?([A-Za-z_][A-Za-z0-9_.:-]*)(?:[\s=][^<>\[\]]*)?(/)?$', re.S)

def parse_markup_token(token):
    if len(token) < 3: return None
    if token.startswith('<') and token.endswith('>'):
        inner = token[1:-1]
        family = '<>'
    elif token.startswith('[') and token.endswith(']'):
        inner = token[1:-1]
        family = '[]'
    else: return None
    m = TAG_RE.fullmatch(inner)
    if not m: return None
    closing = bool(m.group(1))
    selfclosing = bool(m.group(3))
    if closing and selfclosing: return None
    return ('close' if closing else ('single' if selfclosing else 'open'), family, m.group(2).lower())
