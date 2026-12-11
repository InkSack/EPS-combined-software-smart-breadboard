"""Resolve mutually incompatible local pin hypotheses jointly, with abstention."""
from collections import defaultdict

def resolve_collisions(results,sites):
    """Use a bounded beam over connected collision groups. No forced answer.
    A changed hypothesis or a group conflict is always explicit review."""
    siteby={s.id:s for s in sites}
    claims=defaultdict(list)
    for i,r in enumerate(results):
        for k in r.get('proposed_sites',[]):claims[k].append(i)
    graph=defaultdict(set)
    for ids in claims.values():
        if len(ids)>1:
            for i in ids:graph[i].update(j for j in ids if j!=i)
    unseen=set(graph)
    while unseen:
        root=min(unseen);g={root};todo=[root]
        while todo:
            i=todo.pop()
            for j in graph[i]-g:g.add(j);todo.append(j)
        unseen-=g
        order=sorted(g,key=lambda i:(results[i]['status']!='Strong proposal',-float(results[i].get('rank_score',0)),i))
        reserved=frozenset(k for i,r in enumerate(results) if i not in g for k in r.get('proposed_sites',[]))
        beam=[(0.,reserved,[])]
        for i in order:
            r=results[i];opts=r.get('options',[]);top=float(r.get('rank_score',opts[0]['score'] if opts else 0))
            choices=[(j,o) for j,o in enumerate(opts) if o['score']>=top-.14]
            # Either choose a credible non-conflicting alternative or leave this
            # group unresolved. Do not force a weak option to get a full map.
            nxt=[]
            for v,used,dec in beam:
                nxt.append((v-(.42 if r['status']=='Strong proposal' else .18),used,dec+[(i,-1)]))
                for j,o in choices:
                    ids=frozenset(o['sites'])
                    if used&ids:continue
                    nxt.append((v+.16+o['score']-top,used|ids,dec+[(i,j)]))
            beam=sorted(nxt,key=lambda x:x[0],reverse=True)[:64]
        if not beam:continue
        for i,j in beam[0][2]:
            r=results[i];old=r['proposed_sites'][:];r['conflict_original_sites']=old
            if j<0:
                r['proposed_sites']=[];r['pin_evidence']=[];r['status']='Unresolved'
                r['reason']='Competing component claims: no sufficiently plausible non-overlapping set. Review independently.'
            else:
                opt=r['options'][j];r['options']=[opt]+[o for k,o in enumerate(r['options']) if k!=j]
                r['proposed_sites']=opt['sites'];r['rank_score']=opt['score'];r['rank_margin']=0.
                r['status']='Review candidate'
                r['reason']='Joint assignment compared overlapping component hypotheses. Review the selected non-overlapping proposal.'
                supported={e['site'] for e in opt['leads'] if e['score']>=.43 and e['support']>=.6}
                r['pin_evidence']=[{'site':k,'basis':'provisional rail' if k in siteby and siteby[k].rail else 'lead supported' if k in supported else 'geometry only'} for k in opt['sites']]
    return results
