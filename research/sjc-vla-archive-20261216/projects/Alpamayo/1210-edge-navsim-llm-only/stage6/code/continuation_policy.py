"""Apply strict, per-metric continuation rules to the main-seed NAVTEST history."""
METRICS=("pdms","epdms")


def decide(rows):
    history={int(r["epoch"]):r for r in rows}
    end=max(history,default=0)
    if end<4 or end%2 or set(history)!=set(range(1,end+1)):
        return dict(status="WAITING",through_epoch=end)
    if end>=6:
        first_six_best={m:max(history[e][m] for e in range(1,7)) for m in METRICS}
        if not any(value>86.0 for value in first_six_best.values()):
            return dict(status="STOP",through_epoch=end,next_epochs=[],
                        comparison="first_six_absolute_threshold",reason="no_metric_above_86_in_first_six_epochs",
                        first_six_best=first_six_best,threshold=86.0,strict=True)
    if end==4:
        reference={m:history[3][m] for m in METRICS}
        candidates=[history[4]]
        mode="epoch4_vs_epoch3"
    else:
        reference={m:max(history[e][m] for e in range(1,end-1)) for m in METRICS}
        candidates=[history[end-1],history[end]]
        mode="pair_vs_history_before_pair"
    wins=[dict(epoch=r["epoch"],metric=m,value=r[m],previous=reference[m])
          for r in candidates for m in METRICS if r[m]>reference[m]]
    return dict(status="CONTINUE" if wins else "STOP",through_epoch=end,
                next_epochs=[end+1,end+2] if wins else [],comparison=mode,
                reference=reference,wins=wins,strict=True)
