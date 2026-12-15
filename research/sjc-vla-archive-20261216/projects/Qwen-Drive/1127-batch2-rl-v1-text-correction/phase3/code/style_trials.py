"""Test natural one-sentence alternatives to seven pre-existing validated corrections."""
from base import *
from jobs import submit
from tokenizers import Tokenizer

TEXTS={
'c20bc41afe0d564e':["Wait behind the stopped lead vehicle before proceeding through the green light.","Stop behind the lead vehicle before proceeding through the green traffic light.","Wait behind the lead vehicle until it moves through the green light."],
'09bafeccd79e588d':["Stop for the crossing pedestrians and wait for the taxi door to close before turning left.","Wait for the pedestrians to cross and the taxi door to close before turning left.","Stop before the crossing pedestrians and open taxi door, then turn left once clear."],
'8d43c9e9ec625195':["Stop behind the white sedan until the person beside its open door clears the lane.","Stop behind the white sedan and wait for the person at its open door to clear.","Brake behind the stopped sedan and wait until its open door and the nearby pedestrian are clear."],
'a3bdd1c30baf5151':["Stop before turning left and yield to the red sedan and pedestrians.","Stop at the sign and wait for the red sedan and pedestrians before turning left.","Stop at the sign and yield before turning left across the sedan’s path."],
'f52e5760bf7d5065':["Maintain speed and nudge right within the straight lane markings.","Maintain speed and keep slightly right within the straight lane.","Maintain speed and stay right of the left lane split."],
'9e21961dbabf5322':["Turn left on green at a controlled speed, clearing the crosswalk and curb before straightening past the parked cars.","Turn left on green, clearing the crosswalk and curb before straightening into the open lane beside the parked cars.","Turn left on green at a controlled speed, clearing the corner curb and parked cars into the open lane."],
'532e5fee19875265':["Maintain speed and nudge left within the lane to keep clear of the bicycle buffer on the right.","Maintain speed and nudge left to leave clearance from the bicycle lane buffer on the right.","Maintain speed and shift slightly left within the lane to leave clearance from the bicycle lane buffer."],
}
def main():
    tk=Tokenizer.from_file(str(ROOT.parents[1]/'weights/Qwen-Drive-1.0-4B/tokenizer.json'))
    for t,texts in TEXTS.items():
        o=original(case(t)); old=o['reasoning']; prefix=o['assistant_text'][:-len(old)]
        n=len(tk.encode(o['assistant_text'],add_special_tokens=False).ids)
        texts=sorted(texts,key=lambda txt:abs(len(tk.encode(prefix+txt,add_special_tokens=False).ids)-n))
        source=read(WORK3/'history.json')[t]
        for i,txt in enumerate(texts[:2],41):
            dest=WORK3/'style-proposals'/t/f'{i}.json'
            write(dest,{'token':t,'text':txt,'strategy':'精简已通过的修复并近似原句长','parent':'verified_prior_pair',
                        'evidence':read(Path(source['review_path']))['evidence']})
            try:submit(t,i,dest)
            except AssertionError as ex:
                if 'Duplicate text' not in str(ex):raise
if __name__=='__main__':main()
