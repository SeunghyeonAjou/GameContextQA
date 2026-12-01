"""API adapters for the translation benchmark."""
import json
import os
import re
import time
from getpass import getpass
from urllib.request import Request, urlopen

from doloc_pretranslate import response_api


LLM_PROVIDERS = ('openai', 'gemini', 'claude')
KEYS = {'openai': 'OPENAI_API_KEY', 'gemini': 'GEMINI_API_KEY',
        'claude': 'ANTHROPIC_API_KEY', 'google': 'GOOGLE_TRANSLATE_API_KEY'}


def api_key(provider):
    key = (os.environ.get(KEYS[provider]) or getpass(f'{provider} API key (hidden): ')).strip()
    if not key or any(char.isspace() for char in key):
        raise ValueError('A valid API key is required')
    return key


def post(url, headers, body, timeout=120):
    req = Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', **headers})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def llm_request(provider, key):
    if provider == 'openai':
        os.environ[KEYS[provider]] = key
        return response_api

    def send(prompt, model, timeout, max_tokens, *, json_object=False):
        start = time.monotonic()
        if provider == 'gemini':
            if not re.fullmatch(r'[A-Za-z0-9._-]+', model):
                raise ValueError('Provide a Gemini model ID without the models/ prefix')
            config = {'maxOutputTokens': max_tokens or 8192}
            if model == 'gemini-3.1-flash-lite':
                config['thinkingConfig'] = {'thinkingLevel': 'minimal'}
            if json_object:
                config['responseMimeType'] = 'application/json'
            reply = post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
                         {'x-goog-api-key': key},
                         {'contents': [{'parts': [{'text': prompt}]}], 'generationConfig': config}, timeout)
            candidates = reply.get('candidates', [])
            if not candidates or candidates[0].get('finishReason') != 'STOP':
                raise ValueError('Gemini did not complete the translation')
            parts = candidates[0].get('content', {}).get('parts', [])
            text = ''.join(part.get('text', '') for part in parts if not part.get('thought'))
            usage = reply.get('usageMetadata', {})
        elif provider == 'claude':
            settings = {'thinking': {'type': 'disabled'}} if model == 'claude-haiku-5-5' else {}
            reply = post('https://api.anthropic.com/v1/messages',
                         {'x-api-key': key, 'anthropic-version': '2023-06-01'},
                         {'model': model, 'max_tokens': max_tokens or 4096, **settings,
                          'messages': [{'role': 'user', 'content': prompt}]}, timeout)
            if reply.get('stop_reason') != 'end_turn':
                raise ValueError('Claude did not complete the translation')
            text = ''.join(block['text'] for block in reply['content'] if block['type'] == 'text')
            usage = reply.get('usage', {})
            if json_object and (fence := re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text.strip(), re.S)):
                text = fence[1]
        else:
            raise ValueError(f'Unsupported LLM provider: {provider}')
        if not text.strip():
            raise ValueError('Empty translation')
        return text, round((time.monotonic() - start) * 1000), usage

    return send
