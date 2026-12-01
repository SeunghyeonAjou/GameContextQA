import re

COLOR = re.compile(r'<color(?:\s*=\s*[^<>]+)?>((?:(?!</color>).)*?)</color>', re.I|re.S)

BRACKET = re.compile(r'\[([A-Za-z][A-Za-z0-9_-]*)\]((?:(?!\[/\1\]).)*?)\[/\1\]', re.I|re.S)

def find_empty_markup_spans(english: str, translation: str) -> list[str]:
    result=[]
    for label, pattern, content_index in [('color',COLOR,1),('bracket',BRACKET,2)]:
        src=list(pattern.finditer(english))
        if not src:continue
        dst=list(pattern.finditer(translation))
        # Tag inventory/order is separately checked by auto_syntax; if target has
        # fewer matched pairs, this is also unsafe.
        if len(src)!=len(dst):
            result.append(f'{label}_pair_count_changed:{len(src)}->{len(dst)}')
            continue
        for j,(s,d) in enumerate(zip(src,dst),1):
            sc=s.group(content_index);dc=d.group(content_index)
            if sc.strip() and not dc.strip():
                result.append(f'{label}_empty_span_{j}')
    return result
