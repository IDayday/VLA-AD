"""Propose naturally phrased equal-token alternatives around a verified text pair."""
from difflib import SequenceMatcher
import re
from tokenizers import Tokenizer
from base import ROOT, WORK3, case, original, read, write
from shorten import PHRASES

REPHRASE = (
    ('slow to a complete stop', 'stop'), ('slow to a stop', 'stop'),
    ('behind the stationary lead vehicle','behind the stopped lead vehicle'),
    ('lead vehicle','vehicle ahead'), ('lead vehicle','lead car'),
    ('as the gap opens directly ahead','as the gap opens'), ('slowly moving','moving slowly'),
    ('before making the','before starting the'), ('before making the','before the'),
    ('while following','following'), ('while keeping','keeping'), ('while leaving','leaving'),
    ('until it clears the bend','until it clears the left bend'),
    ('rightward curve','right curve'), ('leftward curve','left curve'),
    ('rightward road curve','right bend'), ('left-curving road','left bend'),
    ('the green traffic light','the green light'), ('the green light','the green traffic light'),
    ('and wait for','and yield to'), ('stay centered','keep centered'),
    ('stay clear of','clear'), ('slow down','decelerate'), ('accelerating','speeding up'),
    ('and stay','and remain'), ('slowly','at low speed'), ('at low speed','slowly'),
    ('directly ahead','ahead'), ('the painted divider','the divider'), ('the stop sign','the sign'),
    ('while the pedestrian is','while the pedestrian is standing'), ('the pedestrian is at','the pedestrian is standing at'),
    ('the crossing pedestrians','the pedestrians crossing the road'), ('open door','open car door'),
    ('there is room','there is enough room'), ('a safe gap','a safe following gap'),
    ('slow down behind','slow down to follow'), ('slow behind','slow down behind'),
    ('the lead vehicle','the vehicle directly ahead'), ('with room from','clear of'),
    ('follow the gentle right curve','follow the gentle right bend'), ('the raised curbs','both raised curbs'),
    ('along the right curve','around the right bend'), ('and stay centered','and keep centered'),
    ('in the lane','in the current lane'), ('your lane','your current lane'),
    ('the left curve','the left bend'), ('the right curve','the right bend'),
    ('through the entrance','through the driveway entrance'), ('when safe','when it is safe'),
    ('to turn left','for the left turn'), ('to turn right','for the right turn'),
)
# Individually checked facts and action constraints reused from the approved parent.
CUSTOM = {
    '5a7ffa68b4fe5ef3':'Stop and wait behind the stopped lead vehicle.',
    'd976b2a3db2854c6':'Stop and wait behind the stopped lead vehicle.',
    'f93120c486b65b50':'Stop and wait behind the stopped lead vehicle.',
    'c8359786d5db538c':'Stop and wait behind the stopped lead vehicle.',
    '34d27e7f46425b2b':'Turn left slowly between the red curb and lane posts.',
    '8e7479524b4552ec':'Yield to the crossing taxi before following it around the left bend.',
    'a5b3907c4911574a':'Turn left wide and slow, yielding to pedestrians by the entrance.',
    '8fb4110a350b5f17':'Gently follow the yellow convertible as it pulls away.',
    '2d021ece91625c83':'Follow the red taxi left, keeping right of the divider in the receiving lane.',
    '75f4465d15fa5074':'Yield to the dark sedan on the right before following traffic left.',
    '3f776af1ae6d5d20':'Follow the right bend clear of both raised curbs.',
    '66d6627ec24a5be0':'Ease off and center between the yellow lines and the raised curb.',
    'a47f8102a19858c7':'Maintain speed through the right curve, leaving clearance from the raised curb.',
    '82f361c4a1085ec1':'Slow for the oncoming car in your left lane.',
    '9e21961dbabf5322':'Turn left on green, checking the crosswalk and clearing the curb into the open lane beside parked cars.',
    '41880b9b2b1c5a61':'Yield at the crosswalk before continuing left at the green light once the pedestrians clear.',
    'f52e5760bf7d5065':'Maintain speed and nudge right within the clear lane markings.',
    '8d43c9e9ec625195':'Stop behind the white sedan until the person at its open left door clears the lane.',
    'a3bdd1c30baf5151':'Stop at the sign for the red sedan and pedestrians before turning left.',
    'f0ca9a51b6125a6e':'Yield to the pedestrian and turn left keeping right of the signs.',
    'aff7c9a6995a57a0':'Slow and stay centered through the right bend.',
    '0de63ee79ebd5e32':'Turn left slowly and keep clear of the curbside bin.',
}
def generate():
    tokenizer=Tokenizer.from_file(str(ROOT.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    picks={}
    for t,pair in read(WORK3/'accepted-pairs.json').items():
        best=pair['chosen']; shape=best['style']; parent=shape['corrected']
        if shape['token_delta']==shape['sentence_delta']==0: continue
        existing={read(f)['text'] for f in (WORK3/'jobs'/t).glob('*/request.json')}
        if len(existing)>=9:continue
        orig=original(case(t)); prefix=orig['assistant_text'][:-len(orig['reasoning'])]
        n=len(orig['closed_assistant_token_ids'])-len(orig['turn_ending_token_ids'])
        cands=set()
        if t in CUSTOM:cands.add(CUSTOM[t])
        frontier={parent}
        for _ in range(2):
            wave=set()
            for s in frontier:
                for a,b in PHRASES+REPHRASE:
                    m=re.search(r'\b'+re.escape(a)+r'\b',s,re.I)
                    if m:
                        val=b.capitalize() if m.start()==0 else b
                        wave.add(s[:m.start()]+val+s[m.end():])
            frontier=wave-cands-{parent};cands.update(frontier)
        cands=[s for s in cands if prefix+s not in existing and s!=shape['original'] and len(tokenizer.encode(prefix+s,add_special_tokens=False).ids)==n]
        if cands:
            picks[t]={'parent':best['path'],'original':shape['original'],'approved_parent':parent,
                      'options':sorted(cands,key=lambda s:(s!=CUSTOM.get(t),-SequenceMatcher(None,s,parent).ratio(),s))[:4]}
    write(WORK3/'style-proposals/equal-length.json',picks)
if __name__=='__main__':generate()
