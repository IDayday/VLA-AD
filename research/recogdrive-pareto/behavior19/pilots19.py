import test19 as t
import pilot_v1,pilot_v2
if __name__=='__main__':
    for name,module,workers in [('dev1',pilot_v1,5),('dev2',pilot_v2,6)]:
        t.solve19=module.solve19
        t.run('dev',name,72,workers)
