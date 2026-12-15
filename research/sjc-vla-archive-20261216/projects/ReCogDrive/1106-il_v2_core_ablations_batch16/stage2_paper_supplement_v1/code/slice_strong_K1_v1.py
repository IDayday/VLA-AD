"""Six separate K1 libraries from one exact seven-slot G feedback collection."""
from pathlib import Path
import copy
import pickle
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))
from b13_v2_policy_math import compose,oracle


def main():
    library_path=ROOT/'libraries/S203_ALLTRAIN_PACK6/COMPLETE.json';library=read(library_path)
    assert library['K']==6 and library['pack_only_for_shared_G_feedback']
    base=B16/'feedback/S2/S203_ALLTRAIN_PACK6/K6'
    source_path=base/'merged/v1/L0/COMPLETE.json';source=read(source_path)
    assert source['scenes']==115434 and source['K']==6
    markers=[read(base/f'formal/workers/rank{rank:03d}/COMPLETE.json') for rank in range(1024)]
    assert sum(row['scenes'] for row in markers)==115434 and len({row['physical_device'] for row in markers})==16
    assert read(base/'MIXED_POLICY_GATE.json')['status']=='PASS_B13_IL_NEW_CANDIDATES_OFFICIAL_MIXED_POLICY'
    arrays={key:np.load(path,mmap_mode='r') for key,path in source['arrays'].items()}
    previous=np.load(source['previous']);teacher=np.load(source['teacher_final']['path'])
    assert len(teacher['indices'])==32768 and teacher['final_states'].shape==(32768,7,8,3)
    baseline=read(B16/'resources/NEW_BASELINE.json');meta=read(B16.parent/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
    native=np.load(read(baseline['feedback']['path'])['arrays']['trajectories'],mmap_mode='r')
    payload=pickle.loads(Path(library['conditional_operator_payload']['path']).read_bytes());D0=payload['D0']
    assert abs(D0-baseline['D0'])<1e-10
    for start in range(0,115434,512):
        assert not np.any(arrays['delta'][start:start+512,0])
        assert np.array_equal(arrays['trajectories'][start:start+512,0],native[start:start+512,0])
        norms=np.sqrt(np.square(arrays['delta'][start:start+512,1:].astype(np.float64)).mean(-1))
        caps=np.asarray([2*D0*row['dose'] for row in library['candidates']])
        assert np.all(norms<=caps[None]+1e-6)
    packed_accept=ROOT/'resources/S203_PACKED_G_SOURCE_ACCEPTANCE_V1.json'
    save(packed_accept,dict(status='PASS_S203_FULL_PACKED_G_FEEDBACK',library=ref(library_path),
        source=ref(source_path),scenes=115434,candidates=7,noises=5,Base_all_noise_plans_byte_exact=True,
        all_1024_worker_markers_and_16_devices=True,all_conditional_physical_caps_verified=True,
        packed_Oracle_is_not_a_K1_method_result=True,requires_individual_two_slot_Oracles=True))
    outputs=[]
    for row in library['candidates']:
        slot=row['slot'];dose=row['dose'];width=row['width'];label='L1' if dose==1 else 'L15' if dose==1.5 else 'L2'
        variant=f'S203_K1_W{width}_{label}';libfolder=ROOT/'libraries'/variant;libfolder.mkdir(parents=True,exist_ok=False)
        one_payload=dict(payload,operators=[payload['operators'][slot-1]])
        with (libfolder/'CONDITIONAL.pkl').open('xb') as stream:pickle.dump(one_payload,stream,protocol=5)
        np.savez(libfolder/'PLACEHOLDER.npz',delta=np.zeros((2,384),np.float32))
        destination=B16/'feedback/S2'/variant;merged=destination/'K1/merged/v1/L0';merged.mkdir(parents=True,exist_ok=False)
        own={};indices=[0,slot]
        for key,values in arrays.items():
            shape=list(values.shape);shape[1 if key!='edge' else 2]=2
            if key=='edge':shape[3]=2
            path=merged/(key+'.npy');out=np.lib.format.open_memmap(path,mode='w+',dtype=values.dtype,shape=tuple(shape))
            for start in range(0,115434,512):
                block=values[start:start+512]
                selected=np.take(np.take(block,indices,axis=2),indices,axis=3) if key=='edge' else block[:,indices]
                out[start:start+len(selected)]=selected
                assert np.array_equal(out[start:start+len(selected)],selected)
            out.flush();own[key]=out
        rows=[]
        for population in ['TRAIN','TUNE','TEST']:
            ids=np.asarray(meta['indices'][population]);lookup={int(i):j for j,i in enumerate(ids)}
            p=np.asarray([lookup.get(int(previous[i]),-1) for i in ids])
            t,e=np.asarray(own['terms'][ids]),np.asarray(own['edge'][ids])
            zero=compose(t,e,p,np.zeros(len(ids),np.int64));choice,value=oracle(t,e,p)
            path=merged/(population+'_ORACLE.npz');np.savez(path,indices=ids,choice=choice,selected_ePDMS=value,Base_ePDMS=zero)
            rows.append(dict(population=population,scenes=len(ids),Base_ePDMS=float(zero.mean()),
                Oracle_ePDMS=float(value.mean()),delta=float((value-zero).mean()),fixed_scene_choice_S0_S4=True,
                result=ref(path),not_an_ordinary_result=True,only_Base_plus_this_one_MLP=True))
        teacher_folder=destination/'teacher';teacher_folder.mkdir(parents=True,exist_ok=False)
        target=teacher_folder/'TEACHER32.npz';np.savez(target,indices=teacher['indices'],final_states=teacher['final_states'][:,indices])
        libpath=libfolder/'COMPLETE.json'
        save(libpath,dict(status='FROZEN_B16_S2_CONDITIONAL_LIBRARY',branch='S2',variant=variant,
            kind='S203_CONDITIONAL_MLP',K=1,dose=dose,artifact=ref(libfolder/'PLACEHOLDER.npz'),
            artifact_role='shape-only; actual physical shifts are scene-conditional',
            conditional_operator_payload=ref(libfolder/'CONDITIONAL.pkl'),
            delta_per_scene_path=str((merged/'delta.npy').resolve()),
            parent_packed_library=ref(library_path),parent_slot=slot,fitted_operator=row,
            native_alpha=2.,native_cap_D0=2.,same_MAIN_D48_and_D0=True,
            own_two_candidate_workflow_required=True,no_CEM=True,no_synthetic=True))
        save(teacher_folder/'COMPLETE.json',dict(status='READY_B16_EXACT_NATIVE_G_TEACHER32',
            scenes=32768,candidates=2,teacher_final=ref(target),delta_path=str((merged/'delta.npy').resolve()),
            library=ref(libpath),actual_original_G_targets=True,all_training_indices_identical_to_new_main=True,
            bit_exact_subset_of_actual_packed_G_feedback=True,source_pack=ref(source_path),source_slots=indices))
        fb=merged/'COMPLETE.json'
        save(fb,dict(status='COMPLETE_B13_IL_FULL_POLICY_LIBRARY',K=1,dose=dose,scenes=115434,
            arrays={key:str((merged/(key+'.npy')).resolve()) for key in own},previous=source['previous'],
            teacher_final=ref(target),rows=rows,source_library=ref(libpath),
            official_mixed_policy_gate=source['official_mixed_policy_gate'],
            exact_packed_source=ref(source_path),source_slots=indices,
            joint_two_slot_Oracle_recomputed=True))
        save(destination/'SOURCE_ACCEPTANCE.json',dict(status='PASS_B16_FULL_FEEDBACK_AND_TEACHER',
            K=1,scenes=115434,library=str(libpath),teacher_exact=True,delta_exact=True,
            all_populations_complete=True,full_feedback=str(fb),Oracle=rows,
            own_candidate_feedback_from_exact_packed_collection=ref(packed_accept),
            actual_G_not_reexecuted_six_times=True,source_slots=indices))
        cfg=copy.deepcopy(read(baseline['config']['path']));cfg.pop('engineering_recovery',None)
        cfg.update(name=f'B16_{variant}_S20261027',K=1,lambda_fixed=dose,delta_multiplier=1.,
            workflow_root=str(ROOT/'workflow'),feedback=str(fb),
            behavior_teacher=str(teacher_folder/'COMPLETE.json'),delta_path=str((merged/'delta.npy').resolve()),
            ablation_library=ref(libpath),strong_global_K1=True,
            source_baseline=ref(B16/'resources/NEW_BASELINE.json'),
            no_CEM=True,no_synthetic=True,initialization='same declared native IL G and zero adapter; native Nav1 F, no historical learned initialization')
        cp=ROOT/'configs'/(variant+'.json');save(cp,cfg)
        outputs.append(dict(width=width,dose=dose,source_slot=slot,library=ref(libpath),config=ref(cp),source_accept=ref(destination/'SOURCE_ACCEPTANCE.json')))
        print('STRONG_K1_EXACT_TWO_CANDIDATE_FEEDBACK_READY',variant,flush=True)
    save(ROOT/'resources/S203_SIX_K1_WORKFLOW_INPUTS_V1.json',dict(
        status='READY_S203_SIX_INDEPENDENT_K1_WORKFLOW_INPUTS',models=outputs,
        packed_source_acceptance=ref(packed_accept),no_TEST_hyperparameter_selection=True,
        separate_A_and_F_from_declared_initialization_required=True))


if __name__=='__main__':main()
