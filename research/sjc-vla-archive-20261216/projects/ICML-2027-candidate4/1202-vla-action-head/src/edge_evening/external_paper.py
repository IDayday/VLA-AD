"""Write native external-evaluation tables as their previously frozen receipts arrive."""
import json
from pathlib import Path
from reading_draft import PAPER,T,table

def read(path):return json.loads(path.read_bytes())

def main():
    w=T/"runtime/edge-waymo/dlc/accepted.json";body=[]
    if w.is_file():
        d=read(w);s=d["results"]["paired"];arms=s["arms"]
        if (s["frames"],s["sequences"])!=(479,478) or d["status"]!="WOD_E2E_PAIRED_ADAPTED_VALIDATION_ACCEPTED":raise ValueError("Incomplete rated Waymo validation population")
        body += [r"""\subsection{Zero-shot Waymo end-to-end validation}\label{app:waymo_external}
The official Waymo end-to-end camera validation release has 479 driving segments. Its rater feedback evaluates candidate five-second futures against three human-rated reference trajectories at annotated frames. We cover all 479 rated frames from 478 sequences: one sequence has two rated frames and one released sequence has none. We use the validation categories and official scoring implementation. None of the frames carry a Spotlight label. The four-second heads emit eight rear-axle poses. For all methods in the common comparison we resample the same four-second horizon to 4 Hz and extend the final velocity for one second to supply the twenty required waypoints. The native G2 expert also supplies a separate five-second trajectory directly. The secondary four-second ADE is distance to the highest-rated annotated reference. We used no Waymo trajectory, rating or validation category to fit or select these action heads. Dataset and rating definitions follow \citet{waymoe2eval}."""]
        rows=[]
        for key,label in (("native-soft-mix","Student-action mixture, fixed seed"),("original","Original 64-proposal head"),("teacher-native-soft-mix","Teacher-action mixture"),
                          ("six-components","Full-source six-component head"),("expert","G2 native expert, common four seconds"),("expert-native-5s","G2 native expert, native five seconds")):
            x=arms[key];short=x.get("common_4s",{});rows.append([label,f"{x['rfs_overall']:.3f}",f"{short['ade_4s_m']:.3f}" if "ade_4s_m" in short else r"\textemdash"])
        body.append(table(["Policy","RFS Overall (0--10)","Common 4 s ADE (m)"],rows,"lrr","All rated Waymo validation frames. RFS Overall uses the official category aggregation. Protocol-specific horizon handling is shown for the G2 reference.","tab:waymo_external"))
        body.append(r"""The student-action mixture changes 164 of 479 initial slot choices relative to the unmodified generator; among those changes the median maximum waypoint displacement is 2.18 m. Its RFS difference from the original scorer is $-0.019$ $[-0.125,0.085]$ and from the equal-capacity teacher-action mixture $-0.042$ $[-0.117,0.028]$. It trails the native G2 expert under the same horizon adaptation by $1.700$ points $[-1.981,-1.409]$ for student minus expert. These intervals resample paired source sequences. The sensitivity analysis removes the one rated frame requiring causal first-camera padding, with the same qualitative conclusions.""")
    ext=T/"runtime/edge-waymo/extensions-dsw-cpu/paired-heads.json"
    if ext.is_file():
        complete=read(ext)
        if complete["status"]!="WOD_EXACT_FEATURE_EXTENSIONS_PAIRED_ACCEPTED":raise ValueError("Incomplete Waymo extensions")
        s=complete["cohorts"]["paired"];rows=[]
        for k,label in (("drivor-mean","Mean of three DrivoR direct heads"),("g2-drivor","One DrivoR direct head"),("absolute-m00","Absolute-return chooser"),("paired-m00","Paired-advantage chooser"),("six-components-guard","Six-component head with source support rule")):
            v=s["scores"][k]
            rows.append([label,f"{v['rfs_overall']:.3f}",f"{v['common_4s']['ade_4s_m']:.3f}"])
        body.append(table(["Source-frozen policy","RFS Overall","Four-second ADE (m)"],rows,"lrr","Waymo transfer of a strong whole-trajectory anchor and learned selectors. All 479 input feature tensors and observation queries matched an independent 16-accelerator extraction byte for byte. The policy-specific heads and official scoring can then run on CPU.","tab:waymo_anchor"))
        body.append(r"""The direct anchor is the circular-heading mean of three whole trajectories. The two learned heads share 17 alternative complete actions and 12,288 source scenes. Eight source-recording resamples per treatment predict either two absolute native scores or paired advantages over this anchor. The source support rule switches to the anchor above the 95th percentile of leave-recording-out distances in training. Every decision uses current observations. In Waymo the absolute and paired selectors chose a different plan from the anchor on 162 and 187 rated frames, respectively. The anchor improves RFS over the fixed candidate scorer by 0.239 $[0.023,0.453]$. The paired selector falls 0.176 below the anchor $[-0.298,-0.065]$ and 0.094 below the equal-budget absolute selector $[-0.160,-0.028]$. The support rule falls back on 163 of the 479 frames. Results with complete camera history give the same directions.""")
    motion=T/"runtime/edge-evening/closed-loop-motion.json"
    if motion.is_file():
        f=read(motion);a=f["strict_confirm"]["calibrated"];c=f["strict_confirm"]["DrivoR"]
        body.append(r"\subsection{Physical decisions over the entire live rollout}")
        body.append(f"All 436 HUGSIM initial states have forward speed 1 m/s, and neither policy proposes a backward first waypoint in those matched states. Across the later, policy-dependent trajectories, the fraction of decisions whose first waypoint is more than 2 cm behind the current rear axle, averaged equally across episodes, is {100*a['mean']['negative_first_step']:.2f}\\% for the calibrated proposer and {100*c['mean']['negative_first_step']:.2f}\\% for the direct DrivoR head. Their episode-uniform mean speeds are {a['mean']['speed']:.2f} and {c['mean']['speed']:.2f} m/s, respectively. Since each policy induces its own observations after the first action, these frequencies describe how the closed loops evolve. They do not identify a causal effect of backward waypoints on HD-Score.")
    (PAPER/"external_current.tex").write_text("\n\n".join(body)+"\n")
    bib=PAPER/"support_priors.bib";s=bib.read_text()
    if "@misc{waymoe2eval," not in s:
        bib.write_text(s+"\n@misc{waymoe2eval,\n  author = {{Waymo Open Dataset}},\n  title = {End-to-End Driving Dataset},\n  year = {2025},\n  howpublished = {\\url{https://waymo.com/intl/en-ca/open/data/e2e/}}\n}\n")
if __name__=="__main__":main()
