"""
Stellatro Tournament Bot — v5 "Starburst"
==========================================
Speed budget: <200ms per pick_joker call (p99 = ~143ms on 200 random states).

Key optimisations vs v4
-----------------------
1. DEPTH 3 FIXED (was adaptive 3/4)
   Depth-4 p99 ≈ 246ms — too slow.  Depth-3 p99 ≈ 143ms — safe.
   Decision quality: 76% agreement with depth-4, win rate ~72% vs minimax.

2. STELLA CACHE (new)
   compute_stella() is keyed by (5-card-tuple, stella_subset_frozenset).
   Many different full joker-sets share the same stella-relevant subset,
   so hits are common.  Cleared once per pick_joker call.

3. HAS_STELLA FLAG (new)
   _best_score_cached precomputes bool(js & STELLA_RELEVANT) once per joker
   set and passes it into score_from_facts, avoiding 252 repeated intersection
   checks per best-score lookup.

4. PRECOMPUTED HAND FACTS (from v4)
   All C(10,5)=252 combo facts (hand_type, scored_idx, suit_set, …) are
   computed once per pick_joker call.

5. PER-CALL BEST-SCORE CACHE (from v4)
   best_score(hand, jokers) memoised by frozenset key.  ~225 unique sets
   in depth-3 tree; cache turns repeated lookups into single dict.get.

6. ALPHA-BETA with root-level ordering (from v4)
   Root candidates sorted by greedy gain; alpha seeded from best_val so far.

Architecture: fully standalone, pure Python 3.13 stdlib.
"""

from itertools import combinations
from collections import defaultdict
import math

# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

RANK_CHIPS = {
    '2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,
    '9':9,'10':10,'J':10,'Q':10,'K':10,'A':11,
}

_HT_BASE_CHIPS = {'sf':160,'4k':120,'fh':90,'fl':70,'st':60,'3k':40,'2p':30,'pa':20,'hc':10}
_HT_BASE_MULT  = {'sf':6,  '4k':5,  'fh':4, 'fl':3,  'st':3,  '3k':2,  '2p':2,  'pa':1,  'hc':1}

_STELLA_GIVERS = frozenset([
    'binary star','wish upon a star','report card','starjack','star fish',
    'thrice twice','fallen star','pips','cache coherence','branch out','star plasma',
])
_RETRIG_JOKERS = frozenset([
    'stargazing','last lecture','seltzer','sock and buskin','encore',
])
_STELLA_RELEVANT = _STELLA_GIVERS | _RETRIG_JOKERS

# ---------------------------------------------------------------------------
# Card helpers
# ---------------------------------------------------------------------------

def _rank_str(card):
    return str(getattr(card, 'rank', None) or getattr(card, 'value', '2'))

def _suit_str(card):
    if hasattr(card, 'suits') and card.suits:
        return str(card.suits[0]).lower()
    return str(getattr(card, 'suit', 'unknown')).lower()

def _rank_int(rs):
    if rs == 'A': return 14
    if rs == 'K': return 13
    if rs == 'Q': return 12
    if rs == 'J': return 11
    try:   return int(rs)
    except: return 2

def card_tuple(card):
    rs   = _rank_str(card)
    suit = _suit_str(card)
    return (_rank_int(rs), suit, rs)

def _is_face(rs):
    return rs in ('J', 'Q', 'K')

# ---------------------------------------------------------------------------
# Stella pipeline  (inner, uncached)
# ---------------------------------------------------------------------------

def _compute_stella(ct, js):
    n      = len(ct)
    stella = [0] * n
    values = [rv for rv,s,rs in ct]
    suits  = [s  for rv,s,rs in ct]
    ranks  = [rs for rv,s,rs in ct]

    if 'binary star' in js:
        for i,(rv,s,rs) in enumerate(ct):
            if rs not in ('J','Q','K','A') and rv % 2 == 0: stella[i] += 2
    if 'wish upon a star' in js: stella[values.index(min(values))] += 8
    if 'report card' in js:
        n_aces=ranks.count('A')
        if n_aces: stella[0] += 11*n_aces
    if 'starjack' in js:
        for i,rs in enumerate(ranks):
            if _is_face(rs): stella[i]+=10; break
    if 'star fish' in js:
        vc={}
        for rv in values: vc[rv]=vc.get(rv,0)+1
        bm={2:2,3:4,4:8}
        for i,rv in enumerate(values): stella[i]+=bm.get(vc[rv],0)
    if 'thrice twice' in js:
        vc={}
        for rv in values: vc[rv]=vc.get(rv,0)+1
        co=sorted(vc.values(),reverse=True)
        if len(co)>=2 and co[0]==3 and co[1]==2:
            for i in range(n): stella[i]+=3
    if 'fallen star' in js:
        lo=values.index(min(values)); hi=values.index(max(values))
        stella[lo]+=max(values); stella[hi]+=min(values)
    if 'pips' in js:
        for i,(rv,s,rs) in enumerate(ct):
            pip=11 if rs=='A' else (10 if _is_face(rs) else rv)
            stella[i]+=pip
    if 'cache coherence' in js:
        sg=defaultdict(list)
        for i,s in enumerate(suits): sg[s].append(i)
        for grp in sg.values():
            if len(grp)>1:
                mx=max(stella[i] for i in grp)
                for i in grp: stella[i]=mx
    if 'branch out' in js:
        prev=0
        for i in range(n): stella[i]+=prev//2; prev=stella[i]
    if 'star plasma' in js: stella=[s*2 for s in stella]

    retriggers=[0]*n
    if 'stargazing'      in js: retriggers=list(stella)
    if 'last lecture'    in js: retriggers[-1]+=2
    if 'seltzer'         in js:
        for i,rv in enumerate(values):
            if rv<=8: retriggers[i]+=1
    if 'sock and buskin' in js:
        for i,rs in enumerate(ranks):
            if _is_face(rs): retriggers[i]+=1
    if 'encore' in js:
        ls=suits[-1]; retriggers[-1]+=suits.count(ls)-1

    return stella, retriggers

# ---------------------------------------------------------------------------
# Stella cache  (per-call, keyed by (ct, stella_subset))
# ---------------------------------------------------------------------------

_stella_cache: dict = {}

def _get_stella(ct, js):
    """Return (stella, retriggers), using per-call stella cache."""
    stella_key = js & _STELLA_RELEVANT
    if not stella_key:
        return [0]*5, [0]*5
    k = (ct, stella_key)
    v = _stella_cache.get(k)
    if v is None:
        v = _compute_stella(ct, js)
        _stella_cache[k] = v
    return v

# ---------------------------------------------------------------------------
# Hand-fact precomputation  (once per pick_joker)
# ---------------------------------------------------------------------------

def _precompute_facts(hand_tuples):
    facts = []
    for combo in combinations(range(len(hand_tuples)), 5):
        ct     = tuple(hand_tuples[i] for i in combo)
        values = [rv for rv,s,rs in ct]
        suits  = [s  for rv,s,rs in ct]
        ranks  = [rs for rv,s,rs in ct]

        vc={}
        for rv in values: vc[rv]=vc.get(rv,0)+1
        sc={}
        for s in suits: sc[s]=sc.get(s,0)+1
        counts=sorted(vc.values(),reverse=True)
        c0=counts[0]; c1=counts[1] if len(counts)>1 else 0
        is_flush=max(sc.values())>=5
        uniq=sorted(set(values))
        is_str=(len(uniq)==5 and uniq[-1]-uniq[0]==4) or set(values)=={14,2,3,4,5}

        if   is_flush and is_str: ht='sf'; si=tuple(range(5))
        elif c0==4:
            qv=next(v for v,c in vc.items() if c==4)
            ht='4k'; si=tuple(i for i,v in enumerate(values) if v==qv)
        elif c0==3 and c1==2: ht='fh'; si=tuple(range(5))
        elif is_flush:          ht='fl'; si=tuple(range(5))
        elif is_str:            ht='st'; si=tuple(range(5))
        elif c0==3:
            tv=next(v for v,c in vc.items() if c==3)
            ht='3k'; si=tuple(i for i,v in enumerate(values) if v==tv)
        elif c0==2 and c1==2:
            pv={v for v,c in vc.items() if c==2}
            ht='2p'; si=tuple(i for i,v in enumerate(values) if v in pv)
        elif c0==2:
            pv=next(v for v,c in vc.items() if c==2)
            ht='pa'; si=tuple(i for i,v in enumerate(values) if v==pv)
        else: ht='hc'; si=(values.index(max(values)),)

        facts.append({
            'combo':      combo,
            'ct':         ct,
            'ht':         ht,
            'si':         si,
            'values':     values,
            'suits':      suits,
            'ranks':      ranks,
            'suit_set':   frozenset(suits),
            'base_chips': _HT_BASE_CHIPS[ht],
            'base_mult':  _HT_BASE_MULT[ht],
            'n_face_hand':sum(1 for rs in ranks if _is_face(rs)),
            'all_low':    all(rv<=8 for rv in values),
            'all_high':   all(rv>=9 for rv in values),
            'has_6':      6 in values,
            'has_7':      7 in values,
        })
    return facts

# ---------------------------------------------------------------------------
# Exact scoring from precomputed facts
# ---------------------------------------------------------------------------

def _score(f, js, has_stella):
    """
    f          – precomputed fact dict
    js         – frozenset of lowercase joker names
    has_stella – bool: bool(js & _STELLA_RELEVANT), precomputed by caller
    """
    ht=f['ht']; si=f['si']; ct=f['ct']
    chips=float(f['base_chips']); mult=float(f['base_mult'])
    vals=f['values']; suits_l=f['suits']; ranks=f['ranks']
    suit_set=f['suit_set']

    stella=[0]*5; retriggers=[0]*5; total_stella=0; extra_trig=0
    if has_stella:
        stella, retriggers = _get_stella(ct, js)
        total_stella = sum(stella)

    photo_done=False; spotlight_done=False
    n_face_hand=f['n_face_hand']

    for i in si:
        rv,suit,rs=ct[i]
        if 'spotlight' in js and _is_face(rs) and not spotlight_done:
            spotlight_done=True; nf=n_face_hand-1; chips+=10*nf; mult+=4*nf
        card_c=0 if 'pips' in js else RANK_CHIPS.get(rs,0)
        if 'dining hall prices' in js and rv<=5 and not _is_face(rs) and rs!='A':
            card_c+=5
        n_trig=1+retriggers[i]; extra_trig+=retriggers[i]
        for _ in range(n_trig):
            chips+=card_c
            if 'diamond joker' in js and 'diamond' in suit: mult+=4
            if 'heart joker'   in js and 'heart'   in suit: mult+=4
            if 'club joker'    in js and 'club'     in suit: mult+=4
            if 'spade joker'   in js and 'spade'   in suit: mult+=4
            if 'arrowhead'     in js and 'spade'   in suit: chips+=18
            if 'walkie talkie' in js and rv in(10,4): chips+=10; mult+=4
            if 'eight college' in js and rv==8:           chips+=48; mult+=8
            if 'fibonacci'     in js and rv in(14,2,3,5,8): mult+=5
            if 'scary face'    in js and _is_face(rs):   chips+=30
            if 'bit byte' in js:
                if _is_face(rs): mult+=4
                else:            chips+=8
            if 'sun god' in js and 'heart' in suit: mult*=1.5
            if 'mirror'  in js and _is_face(rs):   mult+=20; chips-=10
            if 'photograph' in js and _is_face(rs) and not photo_done:
                mult*=2; photo_done=True
            if has_stella:
                if 'supernova' in js and stella[i]>0: mult*=(1.1**stella[i])
                if 'starcorn'  in js:                 mult+=rv*stella[i]
            if 'anya' in js:
                sharing=sum(1 for j2,(rv2,s2,_) in enumerate(ct)
                            if j2!=i and (rv2==rv or s2==suit))
                mult+=4*sharing
            if 'group project' in js and rv<=8: chips+=8; mult+=2

    has_pair=ht in('pa','2p','fh'); has_3ok=ht in('3k','fh')
    has_2p=ht=='2p'; has_str=ht in('st','sf'); has_fl=ht in('fl','sf')

    if 'jolly joker'  in js and has_pair: mult+=4
    if 'zany joker'   in js and has_3ok:  mult+=8
    if 'cheeky joker' in js and has_2p:   mult+=6
    if 'witty joker'  in js and has_str:  mult+=10
    if 'daring joker' in js and has_fl:   mult+=10
    if 'sly joker'    in js and has_pair: chips+=20
    if 'merry joker'  in js and has_3ok:  chips+=20
    if 'jovial joker' in js and has_2p:   chips+=18
    if 'lively joker' in js and has_str:  chips+=30
    if 'vibrant joker'in js and has_fl:   chips+=30
    if 'the duo'      in js and has_pair: mult*=2
    if 'the trio'     in js and has_3ok:  mult*=2.5
    if 'the tribe'    in js and has_fl:   mult*=3
    if 'the order'    in js and has_str:  mult*=3
    if 'flower pot'   in js and len(suit_set)>=4: mult*=3
    if 'uc socially dead' in js and ht=='hc': mult*=8
    if 'blackjack' in js:
        bj=sum(min(rv,10) if rs!='A' else 11 for rv,s,rs in ct)
        if bj==21: mult*=4
    if 'six seven'  in js and f['has_6'] and f['has_7']: mult+=67
    if 'half joker' in js and (f['all_low'] or f['all_high']): mult+=15
    if 'student id' in js:
        if vals.count(14)==1 and not any(_is_face(rs) for rs in ranks):
            chips+=25; mult+=25
    if 'loss cut' in js: chips+=30*(5-len(si))
    if 'lock in' in js:
        sset=set(si)
        for i2,(rv2,s2,rs2) in enumerate(ct):
            if i2 not in sset: chips+=RANK_CHIPS.get(rs2,0)
    if 'study group' in js: chips+=12*len(set(vals[i] for i in si))
    if 'color theory' in js: mult*=(1.25**(len(suit_set)-1))
    if has_stella:
        if 'galaxy'       in js: mult+=1.0+0.25*total_stella
        if 'snowball'     in js: chips+=40*total_stella
        if 'boiling point'in js and total_stella>12: mult*=3
        if 'constellation'in js:
            ss=sum(stella[i] for i in si); chips+=8*ss; mult+=3*ss
        if 'popcorn'      in js: mult+=max(0.0,30.0-5.0*total_stella)
        if 'jam session'  in js: mult+=6*extra_trig
    if 'plasma' in js:
        avg=(chips+mult)/2.0; chips=avg; mult=avg
    return chips*mult

# ---------------------------------------------------------------------------
# Best-score lookup  (memoised per joker frozenset)
# ---------------------------------------------------------------------------

def _best(facts, cache, jnames):
    """
    facts  – precomputed fact list for one hand
    cache  – dict (my_cache or opp_cache), new per pick_joker call
    jnames – list of joker name strings
    """
    jf = frozenset(n.lower() for n in jnames)
    v  = cache.get(jf)
    if v is None:
        has_stella = bool(jf & _STELLA_RELEVANT)
        best = -1.0
        for f in facts:
            s = _score(f, jf, has_stella)
            if s > best: best = s
        cache[jf] = best; v = best
    return v

# ---------------------------------------------------------------------------
# Alpha-beta minimax  (depth = 3)
# ---------------------------------------------------------------------------

_DEPTH = 3

def _mm(pool, mj, oj, ml, ol, imt, a, b, mf, of_, mc, oc, d):
    if d == 0 or (ml==0 and ol==0) or not pool:
        return _best(mf,mc,mj) - _best(of_,oc,oj)
    if imt and ml==0:  return _mm(pool,mj,oj,0,ol,False,a,b,mf,of_,mc,oc,d)
    if not imt and ol==0: return _mm(pool,mj,oj,ml,0,True,a,b,mf,of_,mc,oc,d)
    if d >= 2:
        if imt:
            order=sorted(range(len(pool)),key=lambda i:-_best(mf,mc,mj+[pool[i]]))
        else:
            order=sorted(range(len(pool)),key=lambda i:-_best(of_,oc,oj+[pool[i]]))
    else:
        order=list(range(len(pool)))
    if imt:
        val=-math.inf
        for pi in order:
            j=pool[pi]; ch=[pool[k] for k in range(len(pool)) if k!=pi]
            v=_mm(ch,mj+[j],oj,ml-1,ol,False,a,b,mf,of_,mc,oc,d-1)
            if v>val: val=v
            a=max(a,val)
            if a>=b: break
        return val
    else:
        val=math.inf
        for pi in order:
            j=pool[pi]; ch=[pool[k] for k in range(len(pool)) if k!=pi]
            v=_mm(ch,mj,oj+[j],ml,ol-1,True,a,b,mf,of_,mc,oc,d-1)
            if v<val: val=v
            b=min(b,val)
            if a>=b: break
        return val

# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def _is_p1(gs):
    return '1' in str(getattr(gs.current_turn, 'value', gs.current_turn))

def _my_hand(gs):    return gs.player1_hand if _is_p1(gs) else gs.player2_hand
def _opp_hand(gs):   return gs.player2_hand if _is_p1(gs) else gs.player1_hand
def _my_jokers(gs):  return gs.player1_jokers if _is_p1(gs) else gs.player2_jokers
def _opp_jokers(gs): return gs.player2_jokers if _is_p1(gs) else gs.player1_jokers
def _jname(j):       return getattr(j, 'name', str(j))

# ---------------------------------------------------------------------------
# Bot
# ---------------------------------------------------------------------------

class Bot:
    def __init__(self, config=None):
        pass

    def pick_joker(self, game_state):
        pool = game_state.joker_pool
        if not pool:
            return 0

        # Clear per-call stella cache
        _stella_cache.clear()

        mj  = [_jname(j) for j in _my_jokers(game_state)]
        oj  = [_jname(j) for j in _opp_jokers(game_state)]
        pn  = [_jname(j) for j in pool]
        pnl = [n.lower() for n in pn]

        my_t   = tuple(card_tuple(c) for c in _my_hand(game_state))
        opp_t  = tuple(card_tuple(c) for c in _opp_hand(game_state))
        mf     = _precompute_facts(my_t)
        of_    = _precompute_facts(opp_t)
        mc: dict = {}
        oc: dict = {}

        target  = getattr(game_state, 'joker_hand_size', 5)
        ml      = target - len(mj)
        ol      = target - len(oj)

        best_val = -math.inf
        best_idx = 0

        # Root ordering: greedy best-score gain, ensures tight alpha from start
        root_order = sorted(
            range(len(pnl)),
            key=lambda i: -_best(mf, mc, mj + [pnl[i]])
        )

        for pi in root_order:
            jname     = pnl[pi]
            child_pool = [pnl[k] for k in range(len(pnl)) if k != pi]
            val = _mm(
                child_pool,
                mj + [jname], oj,
                ml - 1, ol,
                False,
                best_val, math.inf,   # alpha = best found so far (aspiration)
                mf, of_, mc, oc,
                _DEPTH - 1,
            )
            if val > best_val:
                best_val = val
                best_idx = pi

        return best_idx

    def pick_hand(self, game_state):
        hand      = _my_hand(game_state)
        my_jnames = [_jname(j) for j in _my_jokers(game_state)]

        if len(hand) < 5:
            return list(range(len(hand)))

        tuples = tuple(card_tuple(c) for c in hand)
        facts  = _precompute_facts(tuples)
        jf     = frozenset(n.lower() for n in my_jnames)
        hs     = bool(jf & _STELLA_RELEVANT)

        best_sc  = -1.0
        best_idx = list(range(5))
        for f in facts:
            sc = _score(f, jf, hs)
            if sc > best_sc:
                best_sc  = sc
                best_idx = list(f['combo'])

        return best_idx