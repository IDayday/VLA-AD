"""Compare natural decisions only after native menus and full geometry scores exist."""

import numpy as np
from scipy.stats import binomtest

from data import OUTPUT, read, save, sha


def summary():
    dev_path=OUTPUT/"development-native-scores.json"
    test_path=OUTPUT/"confirmation-native-scores.json"
    dev,test=read(dev_path)["cases"],read(test_path)["cases"]
    assert len(dev)==6 and len(test)==24
    assert not ({r["log"] for r in dev}&{r["log"] for r in test})
    ids=dev[0]["ids"]
    assert all(row["ids"]==ids for row in dev+test)
    dev_ok=~np.array([row["collision"] for row in dev])
    fixed=int(np.argmax(dev_ok.sum(axis=0)))
    compare=[]
    for row in test:
        passes=~np.array(row["collision"])
        raw=read(OUTPUT/"confirmation-infer"/(row["token"]+".json"))
        xy=np.array([a["native_trajectory"] for a in raw["actions"]])[:,:40,:2]
        dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1).mean(axis=-1)
        consensus=int(dist.mean(axis=1).argmin())
        compare.append({"token":row["token"],"log":row["log"],"first":bool(passes[0]),
             "development_fixed":bool(passes[fixed]),"consensus":bool(passes[consensus]),
             "oracle":bool(passes.any()),"all_pass":bool(passes.all()),"all_fail":bool((~passes).all()),
             "mixed":bool(passes.any() and (~passes).any()),"first_rescuable":bool(not passes[0] and passes.any())})
    counts={}
    for label in ("first","development_fixed","consensus","oracle","all_pass","all_fail","mixed","first_rescuable"):
        positives=sum(r[label] for r in compare)
        interval=binomtest(positives,len(compare)).proportion_ci(.95,method="exact")
        counts[label]={"numerator":positives,"denominator":len(compare),"fraction":positives/len(compare),
                       "exact_binomial_95":[interval.low,interval.high]}
    save(OUTPUT/"native-choice-summary.json",{"development_scores_sha256":sha(dev_path),"confirmation_scores_sha256":sha(test_path),
         "development_slot_pass_counts":dev_ok.sum(axis=0).tolist(),"fixed_slot":ids[fixed],
         "sampling_population":"one scene per preselected log; exact interval assumes exchangeable independent logs",
         "counts":counts,"records":compare})


if __name__=="__main__":
    summary()
