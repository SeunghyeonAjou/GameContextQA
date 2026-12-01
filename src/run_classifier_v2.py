#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-command experimental pre-translation classifier, read-only input."""
from __future__ import annotations
import argparse,csv,datetime,json,re,collections,sys
from pathlib import Path
from classifier_v2 import Term, run, load_nlp, safe_csv, text_hash, VERSION
from entity_handoff import PASSING_STATES

ENGLISH_KEYS=('english','English','en','EN','source_text','source','text','Text','영어 원문')
ID_KEYS=('row_uid','id','ID','key','source_id','Source ID','string_id')


def _pick(header,candidates):
    lookup={s.casefold():s for s in header if s}
    for c in candidates:
        if c.casefold() in lookup:return lookup[c.casefold()]
    return ''


def csv_input(path,english_column='',id_column='',role_column=''):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        headers=reader.fieldnames or []
        en=english_column or _pick(headers,ENGLISH_KEYS)
        sid=id_column or _pick(headers,ID_KEYS)
        if not en or en not in headers:raise ValueError('English source column not found. Use --english-column.')
        if sid and sid not in headers:raise ValueError('ID column not found.')
        if role_column and role_column not in headers:raise ValueError('Role column not found.')
        rows=[]
        for i,r in enumerate(reader):
            txt=r.get(en,'') or ''
            # Each CSV occurrence remains distinct even with equal text / absent ID.
            rows.append({'row_uid':str(i),'source_id':str(r.get(sid,'') if sid else ''),
                         'dataset':'csv','game':Path(path).stem,'english':txt,
                         'role':str(r.get(role_column,'') if role_column else '')})
    return rows


def workspace_input(path):
    from review_store import source_data
    _,source=source_data(Path(path))
    return [{'row_uid':v['row_uid'],'source_id':v.get('source_id',''),
             'game':v.get('game',''),'dataset':v.get('dataset',''),
             'english':v['english'],'role':''} for v in source.values()]


def terms_input(path):
    if not path:return []
    p=Path(path)
    if p.suffix.lower()=='.json':
        raw=json.loads(p.read_text(encoding='utf-8-sig'))
        entries=raw.get('items',[]) if isinstance(raw,dict) else raw
        if isinstance(entries,dict):entries=list(entries.values())
        values=[]
        for x in entries:
            if isinstance(x,str):values.append(Term(x,'user_terms'))
            elif isinstance(x,dict):
                if str(x.get('identity','')).casefold()=='excluded':continue
                typ=x.get('type',x.get('type_hint',''))
                if not typ and x.get('identity') in ('auto_approved','needs_review'):
                    typ='CHARACTER'  # old auto-name list is HYPOTHESIS only
                values.append(Term(str(x.get('term',x.get('english_term',''))),'user_terms',
                                   typ if typ in ('CHARACTER','ITEM','LOCATION','ORGANIZATION','SKILL_CONCEPT','EVENT','WORK','OTHER') else '',
                                   bool(x.get('confirmed',False))))
        return [x for x in values if x.text]
    if p.suffix.lower()=='.csv':
        with p.open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
            if rows:
                key=_pick(rows[0].keys(),('term','english_term','용어','name'))
                if not key:raise ValueError('Term CSV needs term / english_term / 용어 column')
                return [Term(str(r[key]),'user_terms',str(r.get('type','')).upper(),
                             str(r.get('confirmed','')).lower() in ('1','true','yes')) for r in rows if r[key]]
        return []
    return [Term(x.strip(),'user_terms') for x in p.read_text(encoding='utf-8-sig').splitlines()
            if x.strip() and not x.strip().startswith('#')]



def workspace_seed_terms(work):
    """English candidate identities only; honor explicit exclusion and sense overrides.

    Never use a Korean name proposal, prior AI translation, or Korean reference.
    """
    work=Path(work)
    defaults=work/'v172_auto_name_defaults.json'
    if not defaults.exists():return []
    raw=json.loads(defaults.read_text(encoding='utf-8-sig'))
    edits_file=work/'v172_auto_name_overrides.json'
    edits=json.loads(edits_file.read_text(encoding='utf-8-sig')).get('items',{}) if edits_file.exists() else {}
    sense_map={'character':'CHARACTER','item':'ITEM','place':'LOCATION',
               'quest':'EVENT','technical':'SKILL_CONCEPT','ui':'OTHER','other':'OTHER'}
    result=[]
    for item in raw.get('items',[]):
        term=str(item.get('term','')).strip()
        if not term:continue
        edit=edits.get(term.casefold(),{})
        identity=str(item.get('identity',''))
        decision=edit.get('identity_decision',edit.get('decision',''))
        if identity=='excluded' and decision not in ('approve',):continue
        if decision=='exclude':continue
        approved=decision in ('approve','correct') and bool(edit.get('manual_user_entered') or decision=='approve')
        sense=edit.get('sense',item.get('sense','character'))
        typ=sense_map.get(sense,'')
        result.append(Term(term,'existing_english_entity_registry',typ,approved))
    return result


def write_csv(dest,headers,rows):
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');w.writeheader()
        for row in rows:
            w.writerow({k:safe_csv(json.dumps(row[k],ensure_ascii=False) if isinstance(row.get(k),(list,dict)) else row.get(k,'')) for k in headers})


def export(analysis,out,model_info,input_name):
    dest=Path(out)
    if dest.exists() and any(dest.iterdir()):raise ValueError('Output directory is not empty: '+str(dest))
    dest.mkdir(parents=True,exist_ok=True)
    mention_headers=('row_uid source_id game dataset english source_hash term mention start end row_shape term_source legacy_row_kind usage entity_type status type_confirmed scores evidence evidence_groups nlp_used '
                     'usage_group_id usage_group_status distinct_usage_texts spelling_route route_reason recommendation_validation validated_span spelling continue_without_hint contrasting_uses entity_handoff').split()
    write_csv(dest/'01_mentions.csv',mention_headers,analysis['mentions'])
    mentions_by_row=collections.defaultdict(list)
    syntax_by_row=collections.defaultdict(list)
    review=collections.defaultdict(list)
    for m in analysis['mentions']:
        mentions_by_row[m['row_index']].append(m)
        if m['spelling_route']=='PRIORITY_REVIEW':
            review[m['usage_group_id']].append(m)
    for s in analysis['syntax']:
        syntax_by_row[s['row_index']].append(s)
    with (dest/'07_occurrences.jsonl').open('w',encoding='utf-8') as stream:
        for i,row in enumerate(analysis['rows']):
            mentions=mentions_by_row.get(i,[])
            record={k:row.get(k,'') for k in ('row_uid','source_id','game','dataset','english')}
            record.update(source_hash=text_hash(row['english']),mentions=mentions,
                          row_shape=analysis['row_shapes'][i],
                          entity_candidates=[{'start':m['start'],'end':m['end'],
                                              'surface':m['mention'],**m['entity_handoff']}
                                             for m in mentions if m['entity_handoff']['state'] in PASSING_STATES],
                          syntax=syntax_by_row.get(i,[]),
                          row_status='classified_spans' if mentions else 'no_candidate',
                          hints=[{'start':(m['validated_span'] or m)['start'],
                                  'end':(m['validated_span'] or m)['end'],'route':m['spelling_route'],
                                  **m['spelling']} for m in mentions if m['spelling']])
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    review_rows=[]
    for group,members in review.items():
        review_rows.append({'usage_group_id':group,'term':members[0]['term'],
                            'occurrences':len(members),
                            'distinct_texts':len({m['source_hash'] for m in members}),
                            'row_uids':[m['row_uid'] for m in members],
                            'reasons':sorted({m['route_reason'] for m in members}),
                            'contrasting_uses':members[0].get('contrasting_uses',[])})
    review_rows.sort(key=lambda r:(-r['occurrences'],-r['distinct_texts'],r['usage_group_id']))
    write_csv(dest/'08_priority_review.csv',
              'usage_group_id term occurrences distinct_texts row_uids reasons contrasting_uses'.split(),review_rows)
    if any(m['legacy_row_kind']!='not_run' for m in analysis['mentions']):
        write_csv(dest/'06_legacy_comparison.csv',
                  'row_uid source_id english term mention start end legacy_row_kind entity_type status scores evidence'.split(),
                  analysis['mentions'])
    syntax_headers=('row_uid source_id english start end text syntax_type action origin reason').split()
    write_csv(dest/'02_syntax.csv',syntax_headers,analysis['syntax'])
    groups=collections.defaultdict(list)
    for m in analysis['mentions']:
        groups[m['term'].casefold()].append(m)
    terms=[];needs=[]
    for k,items in groups.items():
        statuses=collections.Counter(x['status'] for x in items)
        types=collections.Counter(x['entity_type'] for x in items)
        record={'term':items[0]['term'],'occurrences':len(items),
                'distinct_rows':len({x['row_uid'] for x in items}),
                'types':dict(types),'statuses':dict(statuses),
                'unresolved_or_tentative':sum(x['status']!='typed_candidate' for x in items),
                'example_english':[x['english'][:170] for x in items[:4]]}
        terms.append(record)
        for typ in types:
            if typ=='UNKNOWN' or statuses.get('conflict') or statuses.get('tentative'):
                needs.append(record);break
    terms.sort(key=lambda x:-x['occurrences'])
    needs.sort(key=lambda x:(-x['unresolved_or_tentative'],-x['occurrences']))
    write_csv(dest/'03_terms.csv',('term occurrences distinct_rows types statuses unresolved_or_tentative example_english').split(),terms)
    # Suggest groups for review by impact, never 2,000+ automatic approval requests.
    # Full ambiguous groups remain recoverable from 03_terms.csv.
    write_csv(dest/'04_review_groups.csv',('term occurrences distinct_rows types statuses unresolved_or_tentative example_english').split(),
              [x for x in needs if x['distinct_rows']>=3][:150])
    st=collections.Counter(m['status'] for m in analysis['mentions'])
    et=collections.Counter(m['entity_type'] for m in analysis['mentions'])
    sm=collections.Counter(m['action'] for m in analysis['syntax'])
    summary={
        'version':VERSION,'run_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input':str(input_name),'nlp_model':model_info,'rows_with_candidates':len({m['row_index'] for m in analysis['mentions']}),
        'candidate_mentions':len(analysis['mentions']),'candidate_terms':len(analysis['terms']),
        'input_rows':len(analysis['rows']),
        'rows_without_candidates':len(analysis['rows'])-len(mentions_by_row),
        'spelling_routes':dict(collections.Counter(m['spelling_route'] for m in analysis['mentions'])),
        'entity_handoff_counts':dict(collections.Counter(
            f"{m['entity_handoff']['state']}:{m['entity_handoff']['type']}" for m in analysis['mentions'])),
        'priority_review_usage_groups':len(review),
        'status_counts':dict(st),'entity_type_counts':dict(et),
        'syntax_counts':dict(sm),'review_group_candidates':len(needs),'review_group_shortlist_max150':min(150,sum(x['distinct_rows']>=3 for x in needs)),
        'unknown_fraction_of_candidate_mentions':round(sum(m['entity_type']=='UNKNOWN' for m in analysis['mentions'])/max(1,len(analysis['mentions'])),4),
        'IMPORTANT':'Counts describe evidence and output routes, not accuracy or recall. Optional approved spellings are scoped to source spans. Source Korean references are never read and translations are never written.'}
    (dest/'05_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Output:',dest.resolve())
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description='Evidence-only classifier for game translation source strings.')
    inp=p.add_mutually_exclusive_group(required=True)
    inp.add_argument('--csv',type=Path,help='arbitrary EN source CSV (no ID required)')
    inp.add_argument('--work',type=Path,help='existing project workspace; READ ONLY')
    p.add_argument('--output',type=Path,help='empty output folder; default: timestamped folder beside script')
    p.add_argument('--english-column',default='')
    p.add_argument('--id-column',default='')
    p.add_argument('--role-column',default='',help='ONLY explicitly verified metadata role column')
    p.add_argument('--terms',type=Path,help='optional txt/csv/json candidate seed list')
    p.add_argument('--nlp',choices=['off','auto','required'],default='off',
                   help='optional NLP model (default: off)')
    p.add_argument('--model',default='en_core_web_sm')
    p.add_argument('--discovery',choices=['on','off'],default='on',help='off = only terms supplied by --terms or existing-workspace name candidates')
    p.add_argument('--legacy-hints',choices=['on','off'],default='off',help='opt into v1.9.11 pattern hypotheses')
    p.add_argument('--spelling-rules',type=Path,help='optional JSON with exact approved scopes and provisional readings')
    p.add_argument('--limit',type=int,default=0,help='first N rows, for testing')
    args=p.parse_args(argv)
    rows=csv_input(args.csv,args.english_column,args.id_column,args.role_column) if args.csv else workspace_input(args.work)
    if args.limit>0:rows=rows[:args.limit]
    seeds=terms_input(args.terms)
    if args.work and not args.terms:
        # Read existing English candidate names only; do not read approval DB, Korean names or translations.
        seeds=workspace_seed_terms(args.work)
    if args.discovery=='off' and not seeds:
        raise ValueError('--discovery off requires --terms or workspace name candidates')
    nlp,info=load_nlp(args.model,args.nlp)
    print('Rows:',len(rows),'Seed terms:',len(seeds),'NLP:',info,flush=True)
    spelling_rules=json.loads(args.spelling_rules.read_text(encoding='utf-8-sig')) if args.spelling_rules else None
    analysis=run(rows,seeds,nlp,role_column=args.role_column,
                 discover=args.discovery=='on',legacy_hints=args.legacy_hints=='on',spelling_rules=spelling_rules)
    output=args.output or Path(__file__).resolve().parent.parent/('classifier_v2_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    return export(analysis,output,info,args.csv or args.work)

if __name__=='__main__':
    try:main()
    except (ValueError,KeyError,TypeError,FileNotFoundError,RuntimeError) as e:
        print('ERROR:',e,file=sys.stderr);sys.exit(2)
