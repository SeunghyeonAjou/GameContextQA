import re
import marker_reorder as MARK

TAG = re.compile(r'<[^<>\n]+>|\[[^\[\]\n]+\]')

WHITESPACE = re.compile(r'[ \t]+|\r?\n+')

def safe_breaks(source, profile):
    """Mark positions outside a paired markup scope. Don't split a tagged span."""
    closers = set()
    for tok in TAG.finditer(source):
        parsed=MARK.parse_markup_token(tok.group())
        if parsed and parsed[0]=='close':closers.add(parsed[1:])
    stack=[]
    tokens=list(TAG.finditer(source))
    usable=set()
    ti=0
    for ws in WHITESPACE.finditer(source):
        end=ws.end()
        while ti<len(tokens) and tokens[ti].end()<=end:
            info=MARK.parse_markup_token(tokens[ti].group())
            if info and info[1:] in closers:
                if info[0]=='open':stack.append(info[1:])
                elif info[0]=='close':
                    if not stack or stack[-1]!=info[1:]:
                        raise ValueError('Cannot split: invalid source markup nesting')
                    stack.pop()
            ti+=1
        if stack or any(t.start()<end<t.end() for t in tokens[max(0,ti-1):ti+1]):continue
        usable.add(end)
    if stack and ti==len(tokens):
        raise ValueError('Cannot split: unclosed source markup')
    return usable
