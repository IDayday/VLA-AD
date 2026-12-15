"""Combine label, image and one-correction decisions before ranking."""
from collections import Counter


import numpy as np
import pandas as pd
from source_data import ROOT, SEED, read, write, digest
from filtering import classify, TAGS


def front_table():
    pieces=[read(ROOT/"work"/f"front-{i}.json") for i in range(3)]
    fields=["child","front_sha","detail","mixed","wide","spikes","vivid","spread","balance","tight"]
    result=pd.DataFrame([r for block in pieces for r in block],columns=fields)
    assert result.child.is_unique and len(result)==148848
    return result.set_index("child")


def front_flags(table):
    return np.select([table.detail<2.1, table.tight>=55, 
                      (table.balance>=12)&(table.mixed>=2)&(table.spikes<1.5)],
                     ["low_detail","chroma_cluster","chroma_patch"],default="")


def qualified():
    d=pd.read_pickle(ROOT/"work/derived.pkl")
    file=ROOT/"data/views.csv.gz"
    assert digest(file)==read(ROOT/"records/images.json")["digest"]
    primary=pd.read_csv(file,keep_default_na=False)
    extra=pd.DataFrame(read(ROOT/"records/extra-views-0.json"))
    extra["flags"]=extra["flags"].str.join("|")
    correction={r["child"] for r in read(ROOT/"records/single-correction.json") if r["flips"]==1}
    assert correction==set(extra.child)
    assert set(primary.child)==set(d.child[d.quality_ok])
    views=pd.concat([primary,extra],ignore_index=True)
    assert views.child.is_unique and views.images.eq(20).all()
    d["single_correction"]=d.child.isin(correction)
    assert (d.failed_flags[d.single_correction]=="oscillation").all()
    d.loc[d.single_correction,"reason"]="pass"
    d=d.join(views.set_index("child"),on="child",validate="1:1")
    tested=d.reason=="pass"
    assert tested.equals(d.images.notna())
    d.loc[tested & d["flags"].ne(""),"reason"]="image"
    duplicates=d.image_sha.duplicated() & d.image_sha.notna()
    d.loc[duplicates,"reason"]="duplicate_image"
    front=front_table()
    assert set(front.index)==set(views.child)
    front["front_flag"]=front_flags(front)
    d=d.join(front,on="child",validate="1:1")
    suspect=d.reason.eq("pass") & d.front_flag.ne("")
    d.loc[suspect,"reason"]=d.loc[suspect,"front_flag"]
    d["quality_ok"]=d.reason=="pass"
    d=classify(d)
    d["eligible"]=d.quality_ok & d[["tag_"+k for k in TAGS]].any(axis=1)
    d["tie"]=np.random.default_rng(SEED).permutation(len(d))
    d.to_pickle(ROOT/"work/qualified.pkl")
    valid=d[d.quality_ok]
    f=d[d.eligible & d.fast]
    print(d.reason.value_counts())
    print("eligible",d.eligible.sum(),"fast",len(f),f.parent.nunique(),f.parent.value_counts().clip(upper=2).sum())
    print("unique",d[d.eligible].parent.nunique())
    print(valid.groupby("fast")[["tag_"+k for k in TAGS]].sum().T)
    print("tags",valid[["tag_"+k for k in TAGS]].sum(axis=1).value_counts())
    print("fast primary",f[["tag_"+k for k in TAGS]].apply(lambda x:"|".join(np.array(TAGS)[x.values]),axis=1).value_counts().head(12))
    print("images",Counter(views["flags"]))


if __name__=="__main__":
    qualified()
