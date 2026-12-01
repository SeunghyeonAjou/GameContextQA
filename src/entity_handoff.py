"""Attach occurrence-level entity evidence independently of spelling permission."""
from collections import defaultdict

from classifier_routing import recommendation_hold


PASSING_STATES = {'verified_field', 'context_supported', 'name_span_only'}


def scope_evidence(mention):
    span = [mention['start'], mention['end']]
    field = {e['type'] for e in mention['evidence'] if e['source']=='explicit_column'
             and e['span']==span}
    model = {e['type'] for e in mention['evidence'] if e['source']=='spaCy_NER'
             and e['span']==span}
    relations = {e['type'] for e in mention['evidence'] if e['source']=='spaCy_DEP'
                 and e['type'] in ('PROPER','COMMON')
                 and e['governor_pos'] in ('VERB','AUX','ADP')
                 and span[0]<=e['span'][0]<e['span'][1]<=span[1]}
    return field,model,relations


def attach_entity_decisions(mentions, verified_labels=None, *, syntax_only=False):
    """Repeated model observations support a proposal, never a confirmed identity."""
    registry = defaultdict(set)
    for label, types in (verified_labels or {}).items():
        if not isinstance(types,list) or any(not isinstance(kind,str) for kind in types):
            raise ValueError('verified_entity_labels values must be lists of type names')
        registry[label.strip().casefold()].update(types)
    contexts = defaultdict(set)
    inputs = []
    for mention in mentions:
        field,model,relations = scope_evidence(mention)
        surface = mention['mention'].casefold()
        kind = next(iter(model)) if len(model)==1 else 'UNKNOWN'
        registered = registry.get(surface,set())
        aligned = relations=={'PROPER'} and len(model)==1
        candidate = relations=={'PROPER'} and (syntax_only or model or registered)
        boundary_hold = recommendation_hold(
            mention,2,{surface} if registered else set(),syntax_only=syntax_only
        ) if candidate and not field else ''
        # Ignore competing type guesses on other spans and the same text copied elsewhere.
        if aligned and not boundary_hold and not field:
            contexts[surface,kind].add(mention['source_hash'])
        inputs.append((field,model,relations,kind,surface,boundary_hold,registered))
    for mention,(field,model,relations,kind,surface,boundary_hold,registered) in zip(mentions,inputs):
        support = len(contexts[surface,kind])
        if len(field)==1:
            state,kind,reason = 'verified_field',next(iter(field)),'explicit_display_role_on_this_span'
        elif len(field)>1 or len(model)>1 or ('COMMON' in relations and (model or 'PROPER' in relations)):
            state,reason = 'conflict','incompatible_evidence_on_this_span'
        elif relations=={'COMMON'}:
            state,kind,reason = 'ordinary','UNKNOWN','common_nominal_syntax_without_entity_evidence'
        elif boundary_hold:
            state,reason = 'unresolved',boundary_hold
        elif syntax_only and relations=={'PROPER'}:
            state,kind,reason = 'name_span_only','UNKNOWN','proper_nominal_syntax'
        elif relations=={'PROPER'} and registered and model and registered!=model:
            state,kind,reason = 'name_span_only','UNKNOWN','display_type_and_local_model_disagree'
        elif relations=={'PROPER'} and len(model)==1 and (support>=2 or registered==model):
            state='context_supported'
            reason=('exact_display_type_matches_local_model' if registered==model
                    else 'exact_model_span_with_repeated_aligned_context')
        elif relations=={'PROPER'} and (model or registered):
            state,kind,reason = 'name_span_only','UNKNOWN','name_span_has_context_but_type_is_unresolved'
        elif model:
            state,reason = 'model_tentative','insufficient_span_context'
        else:
            state,reason = 'unresolved','no_local_type_basis'
        mention['entity_handoff'] = {
            'state':state,'type':kind,'reason':reason,'model_types':sorted(model),
            'verified_display_types':sorted(registered),
            'distinct_model_contexts':support,
        }
