"""OpenAI Responses API transport retained from the original runner."""
import json
import os
import time
from urllib import request

def response_api(prompt,model,timeout,max_output_tokens,*,json_object=False):
    key=os.environ.get('OPENAI_API_KEY','')
    if not key:raise RuntimeError('Missing OPENAI_API_KEY in this shell.')
    body={'model':model,'input':prompt,'store':False}
    if max_output_tokens is not None:
        body['max_output_tokens']=max_output_tokens
    if json_object:
        body['input']=[{'role':'user','content':prompt}]
        body['text']={'format':{'type':'json_object'}}
    req=request.Request('https://api.openai.com/v1/responses',method='POST',
       data=json.dumps(body,ensure_ascii=False).encode('utf-8'),
       headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    t=time.perf_counter()
    with request.urlopen(req,timeout=timeout) as resp:raw=json.load(resp)
    elapsed=round((time.perf_counter()-t)*1000,1)
    chunks=[c.get('text','') for v in raw.get('output',[]) if v.get('type')=='message' for c in v.get('content',[]) if c.get('type')=='output_text']
    txt='\n'.join(chunks).strip()
    if not txt:raise RuntimeError('Empty output_text; adjust output-token cap or inspect model status '+str(raw.get('status')))
    return txt,elapsed,raw.get('usage',{})
